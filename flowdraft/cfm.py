from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

from .metrics import GenerationMetrics
from .training import soft_forward_kl, split_context_block


@dataclass(frozen=True)
class CfmDrafterConfig:
    block_size: int
    mask_token_id: int
    hidden_size: int
    time_hidden_size: int | None = None
    time_scale: float = 1.0
    teacher_kl_weight: float = 1.0
    hard_ce_weight: float = 0.0
    consistency_weight: float = 0.1
    temporal_drift_weight: float = 0.0
    distill_temperature: float = 1.0
    eps: float = 1e-5


def _view_for(tensor: Tensor, target: Tensor) -> Tensor:
    return tensor.view(*tensor.shape, *([1] * (target.ndim - tensor.ndim)))


def one_hot(ids: Tensor, vocab_size: int, *, dtype: torch.dtype) -> Tensor:
    return F.one_hot(ids, num_classes=vocab_size).to(dtype=dtype)


def normalize_simplex(state: Tensor, eps: float) -> Tensor:
    state = state.clamp_min(0.0)
    return state / state.sum(dim=-1, keepdim=True).clamp_min(eps)


class FlowDraftCfmDrafter(nn.Module):
    """Categorical flow-map drafter using the Orthrus diffusion path.

    The continuous state `x_s` is a relaxed one-hot distribution over the vocab
    for the future draft tokens. We embed it with the frozen token embedding
    matrix, add a small trainable time conditioning vector, and run the existing
    Orthrus diffusion attention path over the shared AR KV cache. The endpoint
    prediction `pi_{s,t}` is the output distribution over the future block.
    """

    def __init__(self, model: Any, config: CfmDrafterConfig) -> None:
        super().__init__()
        self.model = model
        self.config = config
        time_hidden_size = config.time_hidden_size or config.hidden_size
        self.time_mlp = nn.Sequential(
            nn.Linear(2, time_hidden_size),
            nn.SiLU(),
            nn.Linear(time_hidden_size, config.hidden_size),
        )

    @property
    def vocab_size(self) -> int:
        return int(self.model.config.vocab_size)

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def initial_state(self, batch_size: int, draft_len: int, device: torch.device | str) -> Tensor:
        ids = torch.full((batch_size, draft_len), self.config.mask_token_id, dtype=torch.long, device=device)
        return one_hot(ids, self.vocab_size, dtype=self.model.model.embed_tokens.weight.dtype)

    def interpolate(self, x0: Tensor, target_ids: Tensor, t: Tensor) -> Tensor:
        target = one_hot(target_ids, self.vocab_size, dtype=x0.dtype)
        return (1.0 - _view_for(t, x0)) * x0 + _view_for(t, x0) * target

    def _state_embeddings(self, state: Tensor) -> Tensor:
        embeddings = self.model.model.embed_tokens.weight
        return state.to(dtype=embeddings.dtype) @ embeddings

    def _time_embeddings(self, s: Tensor, t: Tensor, seq_len: int, dtype: torch.dtype) -> Tensor:
        time_features = torch.stack([s.float(), t.float()], dim=-1)
        time_emb = self.time_mlp(time_features).to(dtype=dtype) * self.config.time_scale
        return time_emb.unsqueeze(1).expand(-1, seq_len, -1)

    def build_context_cache(self, context_ids: Tensor) -> DynamicCache:
        batch_size, context_length = context_ids.shape
        cache = DynamicCache(config=self.model.config)
        position_ids = torch.arange(context_length, device=context_ids.device).unsqueeze(0).expand(batch_size, -1)
        with torch.no_grad():
            self.model(
                input_ids=context_ids,
                position_ids=position_ids,
                past_key_values=cache,
                use_cache=True,
                is_diffusion_pass=False,
            )
        return cache

    def endpoint_logits(
        self,
        *,
        anchor_ids: Tensor,
        state: Tensor,
        s: Tensor,
        t: Tensor,
        past_key_values: DynamicCache,
        ar_seq_len: int,
    ) -> Tensor:
        batch_size, draft_len, _ = state.shape
        seq_len = draft_len + 1
        anchor_embeds = self.model.model.embed_tokens(anchor_ids[:, None])
        state_embeds = self._state_embeddings(state)
        inputs_embeds = torch.cat([anchor_embeds, state_embeds], dim=1)
        inputs_embeds = inputs_embeds + self._time_embeddings(s, t, seq_len, inputs_embeds.dtype)

        position_ids = torch.arange(ar_seq_len, ar_seq_len + seq_len, device=state.device)
        position_ids = position_ids.unsqueeze(0).expand(batch_size, -1)
        causal_limit = torch.full((batch_size, seq_len), ar_seq_len - 1, dtype=torch.long, device=state.device)

        outputs = self.model(
            inputs_embeds=inputs_embeds,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=False,
            is_diffusion_pass=True,
            causal_limit=causal_limit,
            ar_seq_len=ar_seq_len,
        )
        return outputs.logits[:, :draft_len, :]

    def endpoint_probs(self, **kwargs: Any) -> Tensor:
        return self.endpoint_logits(**kwargs).softmax(dim=-1)

    def flow_step(
        self,
        *,
        anchor_ids: Tensor,
        state: Tensor,
        s: Tensor,
        t: Tensor,
        past_key_values: DynamicCache,
        ar_seq_len: int,
    ) -> tuple[Tensor, Tensor]:
        logits = self.endpoint_logits(
            anchor_ids=anchor_ids,
            state=state,
            s=s,
            t=t,
            past_key_values=past_key_values,
            ar_seq_len=ar_seq_len,
        )
        probs = logits.softmax(dim=-1)
        gamma = (t - s) / (1.0 - s).clamp_min(self.config.eps)
        next_state = state + _view_for(gamma, state) * (probs - state)
        return normalize_simplex(next_state, self.config.eps), logits

    @torch.inference_mode()
    def sample_block(
        self,
        *,
        anchor_ids: Tensor,
        draft_len: int,
        past_key_values: DynamicCache,
        ar_seq_len: int,
        sampling_steps: int,
    ) -> tuple[Tensor, Tensor]:
        state = self.initial_state(anchor_ids.shape[0], draft_len, anchor_ids.device)
        last_logits: Tensor | None = None
        ts = torch.linspace(0.0, 1.0, sampling_steps + 1, device=anchor_ids.device)
        for s_scalar, t_scalar in zip(ts[:-1], ts[1:]):
            s = s_scalar.expand(anchor_ids.shape[0])
            t = t_scalar.expand(anchor_ids.shape[0])
            state, last_logits = self.flow_step(
                anchor_ids=anchor_ids,
                state=state,
                s=s,
                t=t,
                past_key_values=past_key_values,
                ar_seq_len=ar_seq_len,
            )
        if last_logits is None:
            final_t = torch.ones(anchor_ids.shape[0], device=anchor_ids.device)
            last_logits = self.endpoint_logits(
                anchor_ids=anchor_ids,
                state=state,
                s=final_t,
                t=final_t,
                past_key_values=past_key_values,
                ar_seq_len=ar_seq_len,
            )
        return state.argmax(dim=-1), last_logits.softmax(dim=-1)

    def save_aux(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save({"config": asdict(self.config), "time_mlp": self.time_mlp.state_dict()}, path / "cfm_drafter.pt")

    def load_aux(self, path: str | Path) -> None:
        payload = torch.load(Path(path) / "cfm_drafter.pt", map_location="cpu")
        self.time_mlp.load_state_dict(payload["time_mlp"])


def build_cfm_for_model(
    model: Any,
    *,
    block_size: int | None = None,
    mask_token_id: int | None = None,
    **kwargs: Any,
) -> FlowDraftCfmDrafter:
    hidden_size = int(model.config.hidden_size)
    config = CfmDrafterConfig(
        block_size=int(block_size or model.config.block_size),
        mask_token_id=int(mask_token_id if mask_token_id is not None else model.config.mask_token_id),
        hidden_size=hidden_size,
        **kwargs,
    )
    return FlowDraftCfmDrafter(model, config)


def load_cfm_for_model(model: Any, path: str | Path) -> FlowDraftCfmDrafter:
    payload = torch.load(Path(path) / "cfm_drafter.pt", map_location="cpu")
    config = CfmDrafterConfig(**payload["config"])
    drafter = FlowDraftCfmDrafter(model, config)
    drafter.time_mlp.load_state_dict(payload["time_mlp"])
    drafter.to(next(model.parameters()).device)
    drafter.eval()
    return drafter


def cfm_training_loss(
    *,
    drafter: FlowDraftCfmDrafter,
    input_ids: Tensor,
    context_length: int,
    block_size: int,
) -> tuple[Tensor, dict[str, float]]:
    model = drafter.model
    batch = split_context_block(input_ids, context_length=context_length, block_size=block_size)
    batch_size = input_ids.shape[0]
    device = input_ids.device
    draft_len = block_size - 1
    anchor_ids = batch.block_ids[:, 0]
    target_ids = batch.block_ids[:, 1:block_size]

    with torch.no_grad():
        teacher_input = input_ids[:, : context_length + block_size - 1]
        teacher_outputs = model(input_ids=teacher_input, use_cache=False, is_diffusion_pass=False)
        teacher_logits = teacher_outputs.logits[:, context_length : context_length + draft_len, :].detach()
        context_cache = drafter.build_context_cache(batch.context_ids)

    x0 = drafter.initial_state(batch_size, draft_len, device)
    t_diag = torch.rand(batch_size, device=device)
    xt = drafter.interpolate(x0, target_ids, t_diag)
    endpoint_logits = drafter.endpoint_logits(
        anchor_ids=anchor_ids,
        state=xt,
        s=t_diag,
        t=t_diag,
        past_key_values=context_cache,
        ar_seq_len=context_length,
    )
    teacher_kl = soft_forward_kl(
        student_logits=endpoint_logits,
        teacher_logits=teacher_logits,
        temperature=drafter.config.distill_temperature,
    )
    loss = drafter.config.teacher_kl_weight * teacher_kl
    metrics = {"teacher_kl": float(teacher_kl.detach().cpu())}

    if drafter.config.hard_ce_weight > 0:
        hard_ce = F.cross_entropy(endpoint_logits.transpose(1, 2), target_ids)
        loss = loss + drafter.config.hard_ce_weight * hard_ce
        metrics["hard_ce"] = float(hard_ce.detach().cpu())

    if drafter.config.consistency_weight > 0 or drafter.config.temporal_drift_weight > 0:
        t = torch.rand(batch_size, device=device)
        s = torch.rand(batch_size, device=device) * t
        xs = drafter.interpolate(x0, target_ids, s)
        pi_st_logits = drafter.endpoint_logits(
            anchor_ids=anchor_ids,
            state=xs,
            s=s,
            t=t,
            past_key_values=context_cache,
            ar_seq_len=context_length,
        )
        pi_st = pi_st_logits.softmax(dim=-1)
        gamma = (t - s) / (1.0 - s).clamp_min(drafter.config.eps)
        xst = xs + _view_for(gamma, xs) * (pi_st - xs)
        with torch.no_grad():
            pi_tgt = drafter.endpoint_probs(
                anchor_ids=anchor_ids,
                state=xst,
                s=t,
                t=t,
                past_key_values=context_cache,
                ar_seq_len=context_length,
            )
        log_pi_st = pi_st_logits.float().log_softmax(dim=-1)
        consistency = -(pi_tgt.float() * log_pi_st).sum(dim=-1).mean()
        loss = loss + drafter.config.consistency_weight * consistency
        metrics["endpoint_consistency"] = float(consistency.detach().cpu())

        if drafter.config.temporal_drift_weight > 0:
            drift = temporal_drift_loss(
                drafter=drafter,
                anchor_ids=anchor_ids,
                state=xs.detach(),
                s=s.detach(),
                t=t.detach(),
                past_key_values=context_cache,
                ar_seq_len=context_length,
            )
            loss = loss + drafter.config.temporal_drift_weight * drift
            metrics["temporal_drift"] = float(drift.detach().cpu())

    metrics["loss"] = float(loss.detach().cpu())
    return loss, metrics


def temporal_drift_loss(
    *,
    drafter: FlowDraftCfmDrafter,
    anchor_ids: Tensor,
    state: Tensor,
    s: Tensor,
    t: Tensor,
    past_key_values: DynamicCache,
    ar_seq_len: int,
) -> Tensor:
    """Optional ECLD temporal drift term via autograd JVP.

    This is expensive on large transformers, so the default config keeps its
    weight at zero for smoke and first-pass experiments.
    """

    def fn(t_in: Tensor) -> Tensor:
        return drafter.endpoint_probs(
            anchor_ids=anchor_ids,
            state=state,
            s=s,
            t=t_in,
            past_key_values=past_key_values,
            ar_seq_len=ar_seq_len,
        )

    _, d_pi_dt = torch.autograd.functional.jvp(fn, (t,), (torch.ones_like(t),), create_graph=True)
    gamma = (t - s) / (1.0 - s).clamp_min(drafter.config.eps)
    return (_view_for(gamma.square(), d_pi_dt) * d_pi_dt.square()).mean()


@torch.inference_mode()
def cfm_lossless_generate(
    *,
    model: Any,
    drafter: FlowDraftCfmDrafter,
    input_ids: Tensor,
    max_new_tokens: int,
    sampling_steps: int,
    temperature: float = 0.0,
    top_k: int = 20,
    top_p: float = 0.8,
    eos_token_id: int | None = None,
) -> tuple[Tensor, dict[str, Any]]:
    if input_ids.shape[0] != 1:
        raise ValueError("CFM generation currently supports batch_size=1")
    if temperature >= 1e-5:
        raise ValueError("CFM generation currently supports greedy decoding only")

    device = input_ids.device
    eos_token_id = eos_token_id or getattr(model.config, "eos_token_id", None)
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    block_size = int(drafter.config.block_size)
    metrics = GenerationMetrics(draft_block_size=block_size)

    past_key_values = DynamicCache(config=model.config)
    position_ids = torch.arange(num_input_tokens, device=device).unsqueeze(0)
    outputs = model(
        input_ids=input_ids,
        position_ids=position_ids,
        past_key_values=past_key_values,
        use_cache=True,
        is_diffusion_pass=False,
    )
    metrics.initial_forward_passes += 1
    next_token = outputs.logits[:, -1, :].argmax(dim=-1)
    generated = torch.cat([input_ids, next_token[:, None]], dim=1)
    if eos_token_id is not None and next_token.item() == eos_token_id:
        return generated, metrics.finalize(generated.shape[1] - num_input_tokens)

    while generated.shape[1] < max_length:
        start_idx = generated.shape[1] - 1
        seq_len = min(block_size, max_length - start_idx)
        draft_len = seq_len - 1
        if draft_len <= 0:
            break

        draft_tokens, _draft_probs = drafter.sample_block(
            anchor_ids=next_token,
            draft_len=draft_len,
            past_key_values=past_key_values,
            ar_seq_len=start_idx,
            sampling_steps=sampling_steps,
        )
        metrics.drafter_forward_passes += int(sampling_steps)
        proposed_block = torch.cat([next_token[:, None], draft_tokens], dim=1)
        verify_position_ids = torch.arange(start_idx, start_idx + seq_len, device=device).unsqueeze(0)
        verify = model(
            input_ids=proposed_block,
            position_ids=verify_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            is_diffusion_pass=False,
        )
        metrics.verifier_forward_passes += 1
        ar_tokens = verify.logits.argmax(dim=-1)

        matches = draft_tokens == ar_tokens[:, :-1]
        acceptance_len = matches.cumprod(dim=1).sum(dim=1)[0].item()
        metrics.acceptance_length_distribution.append(int(acceptance_len))

        accepted = proposed_block[:, 1 : acceptance_len + 1]
        if accepted.numel() > 0:
            generated = torch.cat([generated, accepted], dim=1)

        if eos_token_id is not None and accepted.numel() > 0:
            eos_positions = (accepted == eos_token_id).nonzero()
            if len(eos_positions) > 0:
                eos_offset = int(eos_positions[0, -1].item())
                generated = generated[:, : generated.shape[1] - accepted.shape[1] + eos_offset + 1]
                past_key_values.crop(generated.shape[1])
                return generated, metrics.finalize(generated.shape[1] - num_input_tokens)

        past_key_values.crop(generated.shape[1])
        correction = ar_tokens[:, acceptance_len]
        if generated.shape[1] < max_length:
            generated = torch.cat([generated, correction[:, None]], dim=1)
            next_token = correction
            if eos_token_id is not None and correction.item() == eos_token_id:
                return generated, metrics.finalize(generated.shape[1] - num_input_tokens)

    return generated[:, :max_length], metrics.finalize(min(max_new_tokens, generated.shape[1] - num_input_tokens))


def write_cfm_metadata(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "cfm_metadata.json").write_text(json.dumps(data, indent=2), encoding="utf-8")

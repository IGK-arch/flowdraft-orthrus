from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache


@dataclass(frozen=True)
class OrthrusBatch:
    context_ids: torch.Tensor
    block_ids: torch.Tensor


def split_context_block(input_ids: torch.Tensor, *, context_length: int, block_size: int) -> OrthrusBatch:
    if input_ids.shape[1] < context_length + block_size:
        raise ValueError(
            f"input_ids length {input_ids.shape[1]} is shorter than context_length + block_size "
            f"({context_length + block_size})"
        )
    return OrthrusBatch(
        context_ids=input_ids[:, :context_length],
        block_ids=input_ids[:, context_length : context_length + block_size],
    )


def soft_forward_kl(
    *,
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    student_logits = student_logits.float()
    teacher_logits = teacher_logits.float()
    student_log_probs = (student_logits / temperature).log_softmax(dim=-1)
    teacher_log_probs = (teacher_logits / temperature).log_softmax(dim=-1)
    teacher_probs = teacher_log_probs.exp()
    kl = (teacher_probs * (teacher_log_probs - student_log_probs)).sum(dim=-1)
    return kl.mean() * (temperature * temperature)


def orthrus_masked_diffusion_loss(
    *,
    model: Any,
    input_ids: torch.Tensor,
    context_length: int,
    block_size: int,
    mask_token_id: int,
    temperature: float = 1.0,
    hard_ce_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Orthrus drafter distillation loss for one anchor block per row."""

    batch = split_context_block(input_ids, context_length=context_length, block_size=block_size)
    batch_size = input_ids.shape[0]
    device = input_ids.device

    with torch.no_grad():
        teacher_input = input_ids[:, : context_length + block_size - 1]
        teacher_outputs = model(
            input_ids=teacher_input,
            use_cache=False,
            is_diffusion_pass=False,
        )
        teacher_logits = teacher_outputs.logits[:, context_length : context_length + block_size - 1, :].detach()

        past_key_values = DynamicCache(config=model.config)
        context_position_ids = torch.arange(context_length, device=device).unsqueeze(0).expand(batch_size, -1)
        model(
            input_ids=batch.context_ids,
            position_ids=context_position_ids,
            past_key_values=past_key_values,
            use_cache=True,
            is_diffusion_pass=False,
        )

    diff_ids = torch.full((batch_size, block_size), mask_token_id, dtype=torch.long, device=device)
    diff_ids[:, 0] = batch.block_ids[:, 0]
    diff_position_ids = torch.arange(context_length, context_length + block_size, device=device)
    diff_position_ids = diff_position_ids.unsqueeze(0).expand(batch_size, -1)
    causal_limit = torch.full((batch_size, block_size), context_length - 1, dtype=torch.long, device=device)

    student_outputs = model(
        input_ids=diff_ids,
        position_ids=diff_position_ids,
        past_key_values=past_key_values,
        use_cache=False,
        is_diffusion_pass=True,
        causal_limit=causal_limit,
        ar_seq_len=context_length,
    )
    student_logits = student_outputs.logits[:, : block_size - 1, :]
    loss = soft_forward_kl(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        temperature=temperature,
    )
    metrics = {"soft_kl": float(loss.detach().cpu())}

    if hard_ce_weight > 0:
        hard_targets = batch.block_ids[:, 1:block_size]
        hard_ce = F.cross_entropy(student_logits.transpose(1, 2), hard_targets)
        loss = loss + hard_ce_weight * hard_ce
        metrics["hard_ce"] = float(hard_ce.detach().cpu())

    metrics["loss"] = float(loss.detach().cpu())
    return loss, metrics

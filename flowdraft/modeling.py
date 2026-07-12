from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from .config import ModelConfig


@dataclass(frozen=True)
class ConversionReport:
    missing_keys: list[str]
    unexpected_keys: list[str]
    trainable_parameters: int
    total_parameters: int


def resolve_torch_dtype(dtype_name: str) -> Any:
    mapping = {
        "auto": "auto",
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def load_base_model_and_tokenizer(config: ModelConfig):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_kwargs: dict[str, Any] = {
        "torch_dtype": resolve_torch_dtype(config.dtype),
        "trust_remote_code": config.trust_remote_code,
    }
    if config.device_map is not None:
        model_kwargs["device_map"] = config.device_map
    if config.attn_implementation:
        model_kwargs["attn_implementation"] = config.attn_implementation

    tokenizer_name = config.tokenizer_name_or_path or config.name_or_path
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=config.trust_remote_code)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(config.name_or_path, **model_kwargs)
    model.eval()
    return model, tokenizer


def load_generation_model_and_tokenizer(config: ModelConfig):
    """Load either a local FlowDraft/Orthrus checkpoint or a HF causal LM."""

    path = Path(config.name_or_path)
    config_path = path / "config.json"
    if path.exists() and config_path.exists():
        raw_config = json.loads(config_path.read_text())
        looks_like_orthrus = (
            raw_config.get("model_type") == "orthrus"
            or (path / "cfm_drafter.pt").exists()
            or ("block_size" in raw_config and "mask_token_id" in raw_config)
        )
        if looks_like_orthrus:
            from transformers import AutoTokenizer
            from src.configuration import OrthrusConfig
            from src.model import OrthrusLM

            tokenizer_name = config.tokenizer_name_or_path or config.name_or_path
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=config.trust_remote_code)
            if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
                tokenizer.pad_token = tokenizer.eos_token
            orthrus_config_dict = dict(raw_config)
            orthrus_config_dict.pop("model_type", None)
            block_size = orthrus_config_dict.pop("block_size", None)
            mask_token_id = orthrus_config_dict.pop("mask_token_id", None)
            orthrus_config = OrthrusConfig(
                **orthrus_config_dict,
                block_size=block_size,
                mask_token_id=mask_token_id,
            )
            model_kwargs: dict[str, Any] = {
                "torch_dtype": resolve_torch_dtype(config.dtype),
                "config": orthrus_config,
            }
            if config.device_map is not None:
                model_kwargs["device_map"] = config.device_map
            model = OrthrusLM.from_pretrained(config.name_or_path, **model_kwargs)
            model.name_or_path = config.name_or_path
            model.eval()
            return model, tokenizer

    model, tokenizer = load_base_model_and_tokenizer(config)
    model.name_or_path = config.name_or_path
    return model, tokenizer


def ensure_mask_token(tokenizer: Any, mask_token: str) -> int:
    mask_token_id = getattr(tokenizer, "mask_token_id", None)
    if mask_token_id is not None:
        return int(mask_token_id)

    vocab = tokenizer.get_vocab()
    if mask_token in vocab:
        return int(vocab[mask_token])

    tokenizer.add_special_tokens({"additional_special_tokens": [mask_token]})
    return int(tokenizer.convert_tokens_to_ids(mask_token))


def _copy_module_parameters(dst: torch.nn.Module, src: torch.nn.Module) -> None:
    dst.load_state_dict(src.state_dict())


def init_diffusion_from_ar(model: torch.nn.Module) -> None:
    for layer in model.model.layers:
        attn = layer.self_attn
        _copy_module_parameters(attn.q_proj_diff, attn.q_proj)
        _copy_module_parameters(attn.k_proj_diff, attn.k_proj)
        _copy_module_parameters(attn.v_proj_diff, attn.v_proj)
        _copy_module_parameters(attn.o_proj_diff, attn.o_proj)
        _copy_module_parameters(attn.q_norm_diff, attn.q_norm)
        _copy_module_parameters(attn.k_norm_diff, attn.k_norm)


def freeze_for_orthrus_drafter(model: torch.nn.Module) -> None:
    trainable_markers = (
        "q_proj_diff",
        "k_proj_diff",
        "v_proj_diff",
        "o_proj_diff",
        "q_norm_diff",
        "k_norm_diff",
    )
    for name, param in model.named_parameters():
        param.requires_grad_(any(marker in name for marker in trainable_markers))


def parameter_counts(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(param.numel() for param in model.parameters())
    trainable = sum(param.numel() for param in model.parameters() if param.requires_grad)
    return trainable, total


def build_orthrus_from_causal_lm(
    base_model: torch.nn.Module,
    *,
    block_size: int,
    mask_token_id: int,
    dtype: torch.dtype | None = None,
) -> tuple[torch.nn.Module, ConversionReport]:
    from src.configuration import OrthrusConfig
    from src.model import OrthrusLM

    config_dict = base_model.config.to_dict()
    config_dict.pop("block_size", None)
    config_dict.pop("mask_token_id", None)
    config_dict["vocab_size"] = int(base_model.config.vocab_size)
    orthrus_config = OrthrusConfig(
        **config_dict,
        block_size=int(block_size),
        mask_token_id=int(mask_token_id),
    )
    model = OrthrusLM(orthrus_config)
    if dtype is not None:
        model.to(dtype=dtype)

    load_result = model.load_state_dict(base_model.state_dict(), strict=False)
    init_diffusion_from_ar(model)
    freeze_for_orthrus_drafter(model)
    trainable, total = parameter_counts(model)
    report = ConversionReport(
        missing_keys=list(load_result.missing_keys),
        unexpected_keys=list(load_result.unexpected_keys),
        trainable_parameters=trainable,
        total_parameters=total,
    )
    return model, report

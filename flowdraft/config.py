from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    name_or_path: str = "Qwen/Qwen3-0.6B"
    tokenizer_name_or_path: str | None = None
    dtype: str = "bfloat16"
    device_map: str | None = None
    attn_implementation: str | None = None
    trust_remote_code: bool = True
    mask_token: str = "<|draft_mask|>"


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int = 128
    temperature: float = 0.0
    top_k: int = 20
    top_p: float = 0.8
    seed: int = 20260708
    warmup_runs: int = 0
    benchmark_runs: int = 1
    use_chat_template: bool = False
    system_prompt: str | None = None


@dataclass(frozen=True)
class ModeConfig:
    name: str
    kind: str
    kwargs: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class BenchmarkConfig:
    experiment_name: str
    output_dir: str
    prompt_file: str
    model: ModelConfig = field(default_factory=ModelConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    modes: list[ModeConfig] = field(default_factory=list)


def _as_mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a JSON object")
    return value


def load_benchmark_config(path: str | Path) -> BenchmarkConfig:
    raw = _as_mapping(json.loads(Path(path).read_text()), "config")
    modes_raw = raw.get("modes", [])
    if not isinstance(modes_raw, list) or not modes_raw:
        raise ValueError("config must define at least one generation mode")

    return BenchmarkConfig(
        experiment_name=str(raw["experiment_name"]),
        output_dir=str(raw["output_dir"]),
        prompt_file=str(raw["prompt_file"]),
        model=ModelConfig(**_as_mapping(raw.get("model", {}), "model")),
        generation=GenerationConfig(**_as_mapping(raw.get("generation", {}), "generation")),
        modes=[
            ModeConfig(
                name=str(_as_mapping(mode, "mode")["name"]),
                kind=str(_as_mapping(mode, "mode")["kind"]),
                kwargs=dict(_as_mapping(mode, "mode").get("kwargs", {}) or {}),
            )
            for mode in modes_raw
        ],
    )

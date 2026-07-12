from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class GenerationMetrics:
    acceptance_length_distribution: list[int] = field(default_factory=list)
    draft_block_size: int | None = None
    drafter_forward_passes: int = 0
    verifier_forward_passes: int = 0
    initial_forward_passes: int = 0
    generated_tokens_for_tpf: int = 0

    def finalize(self, generated_tokens: int) -> dict[str, Any]:
        self.generated_tokens_for_tpf = int(generated_tokens)
        decode_forward_passes = self.drafter_forward_passes + self.verifier_forward_passes
        total_forward_passes = self.initial_forward_passes + decode_forward_passes
        acceptance = self.acceptance_length_distribution
        data = asdict(self)
        data["acceptance_length"] = sum(acceptance) / len(acceptance) if acceptance else None
        data["decode_forward_passes"] = int(decode_forward_passes)
        data["total_forward_passes"] = int(total_forward_passes)
        data["tpf"] = generated_tokens / decode_forward_passes if decode_forward_passes else None
        data["tpf_including_prefill"] = generated_tokens / total_forward_passes if total_forward_passes else None
        return data


@dataclass(frozen=True)
class GenerationRecord:
    mode_name: str
    prompt_id: str
    run_index: int
    prompt: str
    generated_token_ids: list[int]
    generated_only_token_ids: list[int]
    decoded_text: str
    generated_only_text: str
    generation_time_s: float
    input_length: int
    output_length: int
    peak_gpu_memory_bytes: int | None
    internal_metrics: dict[str, Any]
    lossless_match: bool | None = None
    first_difference: dict[str, Any] | None = None

    def to_json(self) -> dict[str, Any]:
        generated_tokens = max(0, self.output_length - self.input_length)
        tokens_per_second = generated_tokens / self.generation_time_s if self.generation_time_s > 0 else None
        ms_per_token = (1000.0 * self.generation_time_s / generated_tokens) if generated_tokens else None
        return {
            "mode_name": self.mode_name,
            "prompt_id": self.prompt_id,
            "run_index": self.run_index,
            "input_length": self.input_length,
            "output_length": self.output_length,
            "generated_tokens": generated_tokens,
            "generation_time_s": self.generation_time_s,
            "tokens_per_second": tokens_per_second,
            "ms_per_token": ms_per_token,
            "peak_gpu_memory_bytes": self.peak_gpu_memory_bytes,
            "lossless_match": self.lossless_match,
            "first_difference": self.first_difference,
            "internal_metrics": self.internal_metrics,
            "generated_token_ids": self.generated_token_ids,
            "generated_only_token_ids": self.generated_only_token_ids,
            "decoded_text": self.decoded_text,
            "generated_only_text": self.generated_only_text,
        }


def first_difference(left: list[int], right: list[int]) -> dict[str, Any] | None:
    max_len = max(len(left), len(right))
    for idx in range(max_len):
        left_value = left[idx] if idx < len(left) else None
        right_value = right[idx] if idx < len(right) else None
        if left_value != right_value:
            return {"index": idx, "left": left_value, "right": right_value}
    return None

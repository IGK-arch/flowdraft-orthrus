from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from .config import BenchmarkConfig, GenerationConfig, ModeConfig
from .cfm import cfm_lossless_generate, load_cfm_for_model
from .data import read_prompt_rows
from .metrics import GenerationRecord, first_difference
from .orthrus_instrumentation import instrumented_orthrus_generate


def _sync_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_memory() -> int | None:
    if torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return None


def _model_device(model: Any) -> torch.device:
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def _tokenize(tokenizer: Any, prompt: str, model: Any, config: GenerationConfig) -> dict[str, torch.Tensor]:
    if config.use_chat_template:
        messages = []
        if config.system_prompt:
            messages.append({"role": "system", "content": config.system_prompt})
        messages.append({"role": "user", "content": prompt})
        encoded = tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        encoded = tokenizer(prompt, return_tensors="pt")
    return {key: value.to(_model_device(model)) for key, value in encoded.items()}


def _generation_kwargs(config: GenerationConfig) -> dict[str, Any]:
    return {
        "max_new_tokens": int(config.max_new_tokens),
        "temperature": float(config.temperature),
        "top_k": int(config.top_k),
        "top_p": float(config.top_p),
    }


def generate_record(
    *,
    model: Any,
    tokenizer: Any,
    mode: ModeConfig,
    prompt_id: str,
    prompt: str,
    generation_config: GenerationConfig,
    run_index: int,
) -> GenerationRecord:
    inputs = _tokenize(tokenizer, prompt, model, generation_config)
    input_length = int(inputs["input_ids"].shape[-1])
    kwargs = _generation_kwargs(generation_config)

    old_block_size = getattr(model.config, "block_size", None)
    _reset_peak_memory()
    _sync_cuda()
    start = time.perf_counter()
    internal_metrics: dict[str, Any]
    with torch.inference_mode():
        if mode.kind == "autoregressive":
            output_ids = model.generate(
                **inputs,
                **kwargs,
                use_diffusion_mode=False,
            )
            generated_tokens = int(output_ids.shape[-1] - input_length)
            internal_metrics = {
                "acceptance_length": None,
                "tpf": 1.0,
                "drafter_forward_passes": 0,
                "verifier_forward_passes": generated_tokens,
                "total_forward_passes": generated_tokens,
                "draft_block_size": None,
            }
        elif mode.kind == "orthrus":
            if "block_size" in mode.kwargs:
                model.config.block_size = int(mode.kwargs["block_size"])
            output_ids, internal_metrics = instrumented_orthrus_generate(
                model,
                input_ids=inputs["input_ids"],
                **kwargs,
            )
        elif mode.kind == "cfm":
            if kwargs["temperature"] >= 1e-5:
                raise ValueError("CFM benchmark mode currently supports greedy decoding only")
            drafter = _load_cfm_drafter(model, mode)
            output_ids, internal_metrics = cfm_lossless_generate(
                model=model,
                drafter=drafter,
                input_ids=inputs["input_ids"],
                max_new_tokens=kwargs["max_new_tokens"],
                sampling_steps=int(mode.kwargs.get("sampling_steps", 1)),
                temperature=kwargs["temperature"],
                top_k=kwargs["top_k"],
                top_p=kwargs["top_p"],
                eos_token_id=getattr(model.config, "eos_token_id", None),
            )
        else:
            raise ValueError(f"Unsupported generation mode: {mode.kind}")
    if old_block_size is not None:
        model.config.block_size = old_block_size
    _sync_cuda()
    elapsed = time.perf_counter() - start

    ids = output_ids[0].detach().cpu().tolist()
    generated_only_ids = ids[input_length:]
    return GenerationRecord(
        mode_name=mode.name,
        prompt_id=prompt_id,
        run_index=run_index,
        prompt=prompt,
        generated_token_ids=ids,
        generated_only_token_ids=generated_only_ids,
        decoded_text=tokenizer.decode(ids, skip_special_tokens=False),
        generated_only_text=tokenizer.decode(generated_only_ids, skip_special_tokens=False),
        generation_time_s=elapsed,
        input_length=input_length,
        output_length=len(ids),
        peak_gpu_memory_bytes=_peak_memory(),
        internal_metrics=internal_metrics,
    )


def _load_cfm_drafter(model: Any, mode: ModeConfig):
    checkpoint_path = str(mode.kwargs.get("checkpoint_path") or "")
    if not checkpoint_path:
        name_or_path = getattr(model, "name_or_path", None)
        if name_or_path is None:
            raise ValueError("cfm mode requires kwargs.checkpoint_path")
        checkpoint_path = str(name_or_path)

    cache = getattr(model, "_flowdraft_cfm_cache", {})
    if checkpoint_path not in cache:
        cache[checkpoint_path] = load_cfm_for_model(model, checkpoint_path)
        model._flowdraft_cfm_cache = cache
    return cache[checkpoint_path]


def run_benchmark(model: Any, tokenizer: Any, config: BenchmarkConfig) -> dict[str, Any]:
    random.seed(config.generation.seed)
    torch.manual_seed(config.generation.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.generation.seed)

    rows = read_prompt_rows(config.prompt_file)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    records: list[GenerationRecord] = []
    baseline_by_run: dict[tuple[str, int], GenerationRecord] = {}

    for warmup in range(config.generation.warmup_runs):
        row = rows[warmup % len(rows)]
        _ = generate_record(
            model=model,
            tokenizer=tokenizer,
            mode=config.modes[0],
            prompt_id=str(row.get("id", warmup)),
            prompt=str(row["prompt"]),
            generation_config=config.generation,
            run_index=-1,
        )

    for run_index in range(config.generation.benchmark_runs):
        for row_index, row in enumerate(rows):
            prompt_id = str(row.get("id", row_index))
            prompt = str(row["prompt"])
            for mode in config.modes:
                record = generate_record(
                    model=model,
                    tokenizer=tokenizer,
                    mode=mode,
                    prompt_id=prompt_id,
                    prompt=prompt,
                    generation_config=config.generation,
                    run_index=run_index,
                )
                key = (prompt_id, run_index)
                if mode.kind == "autoregressive" and key not in baseline_by_run:
                    baseline_by_run[key] = record
                    record = _with_lossless(record, True, None)
                else:
                    baseline = baseline_by_run.get(key)
                    diff = first_difference(
                        baseline.generated_token_ids if baseline else [],
                        record.generated_token_ids,
                    )
                    record = _with_lossless(record, diff is None, diff)
                records.append(record)

    result_rows = [record.to_json() for record in records]
    (output_dir / "records.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in result_rows),
        encoding="utf-8",
    )
    summary = summarize_records(result_rows)
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def _with_lossless(
    record: GenerationRecord,
    lossless_match: bool | None,
    diff: dict[str, Any] | None,
) -> GenerationRecord:
    return GenerationRecord(
        mode_name=record.mode_name,
        prompt_id=record.prompt_id,
        run_index=record.run_index,
        prompt=record.prompt,
        generated_token_ids=record.generated_token_ids,
        generated_only_token_ids=record.generated_only_token_ids,
        decoded_text=record.decoded_text,
        generated_only_text=record.generated_only_text,
        generation_time_s=record.generation_time_s,
        input_length=record.input_length,
        output_length=record.output_length,
        peak_gpu_memory_bytes=record.peak_gpu_memory_bytes,
        internal_metrics=record.internal_metrics,
        lossless_match=lossless_match,
        first_difference=diff,
    )


def summarize_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[str(record["mode_name"])].append(record)

    summary: dict[str, Any] = {"modes": {}}
    for mode_name, rows in grouped.items():
        generated = [row["generated_tokens"] for row in rows]
        tok_s = [row["tokens_per_second"] for row in rows if row["tokens_per_second"] is not None]
        ms_tok = [row["ms_per_token"] for row in rows if row["ms_per_token"] is not None]
        tpf = [
            row["internal_metrics"].get("tpf")
            for row in rows
            if row["internal_metrics"].get("tpf") is not None
        ]
        acceptance = [
            row["internal_metrics"].get("acceptance_length")
            for row in rows
            if row["internal_metrics"].get("acceptance_length") is not None
        ]
        lossless_values = [row["lossless_match"] for row in rows if row["lossless_match"] is not None]
        summary["modes"][mode_name] = {
            "runs": len(rows),
            "mean_generated_tokens": _mean(generated),
            "mean_tokens_per_second": _mean(tok_s),
            "mean_ms_per_token": _mean(ms_tok),
            "mean_tpf": _mean(tpf),
            "mean_acceptance_length": _mean(acceptance),
            "lossless_rate": _mean([1.0 if value else 0.0 for value in lossless_values]),
        }
    return summary


def _mean(values: list[float | int]) -> float | None:
    return sum(values) / len(values) if values else None

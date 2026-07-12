#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an Orthrus-style masked-diffusion drafter.")
    parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--text-file", default="data/smoke_corpus.txt")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--context-length", type=int, default=256)
    parser.add_argument("--block-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--distill-temperature", type=float, default=1.0)
    parser.add_argument("--hard-ce-weight", type=float, default=0.0)
    parser.add_argument("--dtype", default="bfloat16", choices=["auto", "float32", "float16", "bfloat16"])
    parser.add_argument("--device", default=None)
    parser.add_argument("--device-map", default=None)
    parser.add_argument("--attn-implementation", default=None)
    parser.add_argument("--mask-token", default="<|draft_mask|>")
    parser.add_argument("--seed", type=int, default=20260708)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--allow-cpu", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch
    from torch.utils.data import DataLoader
    from tqdm.auto import tqdm

    from flowdraft.config import ModelConfig
    from flowdraft.data import TokenBlockDataset, read_texts, tokenize_texts
    from flowdraft.modeling import (
        build_orthrus_from_causal_lm,
        ensure_mask_token,
        load_base_model_and_tokenizer,
        parameter_counts,
        resolve_torch_dtype,
    )
    from flowdraft.training import orthrus_masked_diffusion_loss

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        if torch.cuda.get_device_capability(0)[0] < 8 and "FLOWDRAFT_DISABLE_FLEX" not in os.environ:
            os.environ["FLOWDRAFT_DISABLE_FLEX"] = "1"

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and not args.allow_cpu:
        raise SystemExit(
            "CPU training is disabled by default because Orthrus training uses FlexAttention. "
            "Pass --allow-cpu only for import/debug checks."
        )

    model_config = ModelConfig(
        name_or_path=args.base_model,
        tokenizer_name_or_path=args.tokenizer,
        dtype=args.dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_implementation,
        trust_remote_code=True,
        mask_token=args.mask_token,
    )
    base_model, tokenizer = load_base_model_and_tokenizer(model_config)
    mask_token_id = ensure_mask_token(tokenizer, args.mask_token)
    if len(tokenizer) != base_model.get_input_embeddings().num_embeddings:
        base_model.resize_token_embeddings(len(tokenizer))

    dtype = resolve_torch_dtype(args.dtype)
    orthrus_dtype = dtype if isinstance(dtype, torch.dtype) else None
    model, report = build_orthrus_from_causal_lm(
        base_model,
        block_size=args.block_size,
        mask_token_id=mask_token_id,
        dtype=orthrus_dtype,
    )
    del base_model
    model.to(device)
    model.train()

    texts = read_texts(args.text_file)
    token_ids = tokenize_texts(tokenizer, texts, add_eos=True)
    dataset = TokenBlockDataset(
        token_ids,
        context_length=args.context_length,
        block_size=args.block_size,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, drop_last=True)

    trainable, total = parameter_counts(model)
    optimizer = torch.optim.AdamW(
        [param for param in model.parameters() if param.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    def lr_lambda(step: int) -> float:
        if args.warmup_steps > 0 and step < args.warmup_steps:
            return max(1e-8, step / args.warmup_steps)
        return 1.0

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "train_metrics.jsonl"
    metadata = {
        "base_model": args.base_model,
        "context_length": args.context_length,
        "block_size": args.block_size,
        "num_samples": args.num_samples,
        "batch_size": args.batch_size,
        "max_steps": args.max_steps,
        "mask_token_id": mask_token_id,
        "trainable_parameters": trainable,
        "total_parameters": total,
        "conversion_report": {
            "missing_keys": report.missing_keys,
            "unexpected_keys": report.unexpected_keys,
        },
    }
    (output_dir / "training_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    step = 0
    progress = tqdm(total=args.max_steps, desc="Orthrus baseline", dynamic_ncols=True)
    with metrics_path.open("w", encoding="utf-8") as metrics_file:
        try:
            while step < args.max_steps:
                for batch in loader:
                    if step >= args.max_steps:
                        break
                    input_ids = batch["input_ids"].to(device)
                    loss, metrics = orthrus_masked_diffusion_loss(
                        model=model,
                        input_ids=input_ids,
                        context_length=args.context_length,
                        block_size=args.block_size,
                        mask_token_id=mask_token_id,
                        temperature=args.distill_temperature,
                        hard_ce_weight=args.hard_ce_weight,
                    )
                    if not torch.isfinite(loss):
                        raise FloatingPointError(
                            f"Non-finite loss at step {step + 1}: {metrics}. "
                            "Try --dtype float32 and a lower --learning-rate on T4."
                        )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(
                            [param for param in model.parameters() if param.requires_grad],
                            args.grad_clip,
                        )
                    optimizer.step()
                    scheduler.step()

                    step += 1
                    row = {
                        "step": step,
                        "lr": scheduler.get_last_lr()[0],
                        **metrics,
                    }
                    metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
                    metrics_file.flush()
                    progress.update(1)
                    progress.set_postfix(loss=f"{metrics['loss']:.4f}", lr=f"{row['lr']:.2e}")
                    if step == 1 or step % args.log_every == 0:
                        print(json.dumps(row, sort_keys=True))
                    if args.save_every > 0 and step % args.save_every == 0:
                        save_checkpoint(model, tokenizer, output_dir / f"checkpoint-{step}")
        finally:
            progress.close()

    save_checkpoint(model, tokenizer, output_dir / "final")
    print(json.dumps({"output_dir": str(output_dir), "steps": step}, sort_keys=True))


def save_checkpoint(model, tokenizer, path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


if __name__ == "__main__":
    main()

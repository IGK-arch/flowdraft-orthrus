#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FlowDraft AR/Orthrus benchmark harness.")
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    from flowdraft.benchmark import run_benchmark
    from flowdraft.config import load_benchmark_config
    from flowdraft.modeling import ensure_mask_token, load_generation_model_and_tokenizer

    config = load_benchmark_config(args.config)
    model, tokenizer = load_generation_model_and_tokenizer(config.model)
    mask_token_id = ensure_mask_token(tokenizer, config.model.mask_token)
    if hasattr(model.config, "mask_token_id") and getattr(model.config, "mask_token_id", None) is None:
        model.config.mask_token_id = mask_token_id
    summary = run_benchmark(model, tokenizer, config)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

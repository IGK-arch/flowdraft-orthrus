from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable

import torch
from torch.utils.data import Dataset


def read_prompt_rows(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "prompt" not in row and "text" not in row:
                raise ValueError(f"Missing prompt/text field in {path}:{line_number}")
            rows.append(row)
    return rows


def read_texts(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix == ".jsonl":
        rows = read_prompt_rows(path)
        return [str(row.get("text") or row.get("prompt") or "") for row in rows]
    text = path.read_text(encoding="utf-8")
    chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
    return chunks or [text]


def tokenize_texts(tokenizer: Any, texts: Iterable[str], *, add_eos: bool = True) -> list[int]:
    token_ids: list[int] = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded["input_ids"])
        if add_eos and tokenizer.eos_token_id is not None:
            token_ids.append(int(tokenizer.eos_token_id))
    return token_ids


class TokenBlockDataset(Dataset[dict[str, torch.Tensor]]):
    """Samples fixed-length context+block spans from a packed token stream."""

    def __init__(
        self,
        token_ids: list[int],
        *,
        context_length: int,
        block_size: int,
        num_samples: int,
        seed: int,
    ) -> None:
        self.window = int(context_length + block_size)
        if len(token_ids) < self.window:
            repeats = (self.window // max(1, len(token_ids))) + 1
            token_ids = (token_ids * repeats)[: self.window]
        self.token_ids = token_ids
        self.context_length = int(context_length)
        self.block_size = int(block_size)
        self.num_samples = int(num_samples)
        self.seed = int(seed)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        rng = random.Random(self.seed + index)
        max_start = len(self.token_ids) - self.window
        start = rng.randint(0, max_start) if max_start > 0 else 0
        ids = self.token_ids[start : start + self.window]
        return {"input_ids": torch.tensor(ids, dtype=torch.long)}

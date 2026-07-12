# FlowDraft Workbench

This branch adds a small FlowDraft workbench on top of upstream Orthrus.

## Scope

- `flowdraft/`: reusable package for model conversion, data loading, metrics, and benchmarking.
- `scripts/train_orthrus_baseline.py`: Qwen3-to-Orthrus conversion plus masked-diffusion drafter training.
- `scripts/run_flowdraft_benchmark.py`: AR-vs-Orthrus benchmark with losslessness checks.
- `data/smoke_corpus.txt`: tiny local corpus for pipeline smoke tests.
- `data/smoke_prompts.jsonl`: tiny prompt suite for generation smoke tests.
- `notebooks/flowdraft_kaggle_t4.ipynb`: Kaggle T4 notebook for the full smoke experiment chain.

CFM is implemented as a first research prototype. The current goal is to keep the Orthrus-style baseline and measurement loop reliable while iterating on the CFM drafter objective.

## Smoke Training

Install the project in the target GPU environment first:

```bash
uv pip install -e .
```

```bash
python scripts/train_orthrus_baseline.py \
  --base-model Qwen/Qwen3-0.6B \
  --text-file data/smoke_corpus.txt \
  --output-dir outputs/orthrus_qwen3_0_6b_smoke \
  --context-length 128 \
  --block-size 16 \
  --num-samples 1024 \
  --batch-size 1 \
  --max-steps 20 \
  --dtype bfloat16
```

For a real first pass, increase `--max-steps` and point `--text-file` to a larger packed corpus.

## Smoke Benchmark

```bash
python scripts/run_flowdraft_benchmark.py \
  --config configs/flowdraft_smoke_benchmark.json
```

Outputs:

- `outputs/flowdraft_smoke_benchmark/records.jsonl`
- `outputs/flowdraft_smoke_benchmark/summary.json`

## Notes

- The training script freezes the AR backbone and trains only the diffusion projections/norms.
- The training objective is soft forward KL from frozen AR teacher logits to diffusion drafter logits.
- The instrumented Orthrus loop mirrors upstream `OrthrusLM.generate` and records acceptance length, TPF, and forward-pass counts.
- Generation losslessness is checked by token-ID equality against the AR baseline for greedy decoding.

## CFM Drafter Training

After the Orthrus masked-diffusion baseline exists, continue from that checkpoint:

```bash
python scripts/train_cfm_drafter.py \
  --model outputs/orthrus_qwen3_0_6b_smoke/final \
  --text-file data/smoke_corpus.txt \
  --output-dir outputs/flowdraft_cfm_qwen3_0_6b_smoke \
  --context-length 128 \
  --block-size 16 \
  --num-samples 1024 \
  --batch-size 1 \
  --max-steps 20 \
  --teacher-kl-weight 1.0 \
  --consistency-weight 0.1 \
  --temporal-drift-weight 0.0 \
  --dtype bfloat16
```

The CFM state is a relaxed categorical simplex over future draft tokens. It is
embedded through the frozen token embedding matrix and routed through the
Orthrus diffusion path over the same AR KV cache.

The smoke default uses endpoint consistency but keeps temporal drift off because
the JVP term is expensive. Enable it with `--temporal-drift-weight` after the
basic CFM loss and benchmark are stable.

## CFM Benchmark

```bash
python scripts/run_flowdraft_benchmark.py \
  --config configs/flowdraft_cfm_smoke_benchmark.json
```

This compares:

- AR baseline;
- Orthrus masked-diffusion drafter;
- FlowDraft CFM drafter with 1 jump;
- FlowDraft CFM drafter with 2 jumps.

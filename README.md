# FlowDraft: Categorical Flow-Map Drafting for Lossless Parallel Decoding

FlowDraft is a research workbench for testing whether a Categorical Flow Map
(CFM) drafter can improve acceptance length in the Orthrus lossless
parallel-decoding framework.

Orthrus accelerates a frozen autoregressive language model by training a
diffusion-style drafter that proposes a block of future tokens in parallel over
a shared KV cache. The frozen AR head then verifies the proposal, so the final
generation remains exactly lossless with respect to the base model. FlowDraft
keeps this verifier unchanged and replaces the masked-diffusion proposal model
with a CFM-style drafter trained to produce a more coherent joint proposal over
the draft block.

This repository is based on the upstream Orthrus implementation:

```text
https://github.com/chiennv2000/orthrus
```

The code here adds the FlowDraft training, CFM drafter, benchmark harness, and
Kaggle/DataSphere notebooks used for our project experiments.

## Research Question

Orthrus speedup is bounded by the number of draft tokens accepted by the frozen
AR verifier. The original drafter is a single-step masked-diffusion module. Our
hypothesis is:

```text
A categorical flow-map drafter can produce a higher-fidelity block proposal,
increase acceptance length, and improve tokens per forward pass while preserving
the exact lossless Orthrus verifier.
```

The target comparison is:

1. AR baseline.
2. Orthrus masked-diffusion drafter.
3. FlowDraft CFM drafter, 1 jump.
4. FlowDraft CFM drafter, few jumps.

## Technical Setup

The current prototype targets a tractable 0.6B-scale setting:

```text
Base model: Qwen/Qwen3-0.6B
Context length: 512
Draft block size: K = 32
Primary decoding mode: T = 0 greedy
Hardware target: Kaggle T4 / DataSphere GPU
```

The project intentionally separates three pieces:

- Orthrus baseline reproduction on Qwen3-0.6B.
- CFM drafter training from an Orthrus checkpoint.
- Lossless benchmark harness for AR, Orthrus, and CFM modes.

## What Is Implemented

### Orthrus Baseline Training

`scripts/train_orthrus_baseline.py` converts a Qwen3 causal LM into an Orthrus
model, freezes the AR backbone, initializes the diffusion projections from the
AR attention projections, and trains only the drafter parameters.

Trainable components:

```text
q_proj_diff
k_proj_diff
v_proj_diff
o_proj_diff
q_norm_diff
k_norm_diff
```

Training objective:

```text
loss = AR teacher KL + hard_ce_weight * hard CE
```

The hard CE term is useful for improving greedy argmax acceptance on small
training runs.

### FlowDraft CFM Drafter

`flowdraft/cfm.py` implements a CFM drafter over the categorical simplex. The
future draft block is represented as relaxed token distributions. The relaxed
state is embedded through the token embedding matrix and routed through the
Orthrus diffusion path over the shared AR KV cache.

The CFM loss supports:

- AR-teacher KL distillation.
- Optional hard CE on target draft tokens.
- Endpoint consistency / self-distillation.
- Optional temporal drift term.

The CFM inference path currently supports greedy `T = 0` lossless verification.

### Benchmark Harness

`scripts/run_flowdraft_benchmark.py` compares generation modes on the same
held-out prompts and writes:

```text
records.jsonl
summary.json
```

Metrics:

- `lossless_rate`
- `mean_acceptance_length`
- `mean_tpf`
- `mean_tokens_per_second`
- `mean_ms_per_token`
- `mean_generated_tokens`

For research interpretation, `mean_acceptance_length` and `mean_tpf` are the
main algorithmic metrics. Wall-clock throughput on T4/eager is diagnostic, not
paper-scale performance.

## Repository Layout

```text
flowdraft/
  benchmark.py                 Benchmark runner and summary metrics
  cfm.py                       Categorical flow-map drafter
  config.py                    JSON config dataclasses
  data.py                      Prompt/text readers and token block dataset
  metrics.py                   Generation record helpers
  modeling.py                  Model loading and Qwen-to-Orthrus conversion
  orthrus_instrumentation.py   Instrumented Orthrus generate loop
  training.py                  Orthrus baseline loss

scripts/
  train_orthrus_baseline.py
  train_cfm_drafter.py
  run_flowdraft_benchmark.py

notebooks/
  flowdraft_kaggle_t4.ipynb
  flowdraft_datasphere.ipynb

configs/
  flowdraft_smoke_benchmark.json
  flowdraft_cfm_smoke_benchmark.json

data/
  smoke_corpus.txt
  smoke_prompts.jsonl
```

## Quick Smoke Run

The smoke run is only for checking that the pipeline works.

```bash
python scripts/train_orthrus_baseline.py \
  --base-model Qwen/Qwen3-0.6B \
  --tokenizer Qwen/Qwen3-0.6B \
  --text-file data/smoke_corpus.txt \
  --output-dir outputs/orthrus_qwen3_0_6b_smoke \
  --context-length 128 \
  --block-size 16 \
  --num-samples 1024 \
  --batch-size 1 \
  --max-steps 20 \
  --dtype float32 \
  --attn-implementation eager \
  --hard-ce-weight 0.1
```

```bash
python scripts/train_cfm_drafter.py \
  --model outputs/orthrus_qwen3_0_6b_smoke/final \
  --tokenizer Qwen/Qwen3-0.6B \
  --text-file data/smoke_corpus.txt \
  --output-dir outputs/flowdraft_cfm_qwen3_0_6b_smoke \
  --context-length 128 \
  --block-size 16 \
  --num-samples 1024 \
  --batch-size 1 \
  --max-steps 20 \
  --dtype float32 \
  --attn-implementation eager \
  --teacher-kl-weight 1.0 \
  --hard-ce-weight 0.1 \
  --consistency-weight 0.05
```

```bash
python scripts/run_flowdraft_benchmark.py \
  --config configs/flowdraft_cfm_smoke_benchmark.json
```

## Kaggle / DataSphere Experiments

Use the notebooks for reproducible GPU runs:

```text
notebooks/flowdraft_kaggle_t4.ipynb
notebooks/flowdraft_datasphere.ipynb
```

The notebooks build:

- a medium training corpus from WikiText-103 train, GSM8K train, and MBPP train;
- a held-out benchmark prompt set from WikiText-103 validation, GSM8K test, and
  MBPP test;
- Orthrus K=32 baseline checkpoints;
- FlowDraft CFM checkpoints;
- AR vs Orthrus and AR vs CFM benchmark summaries.

Recommended sanity parameters:

```python
CONTEXT_LENGTH = 512
BLOCK_SIZE = 32
BATCH_SIZE = 1
NUM_SAMPLES = 30_000
ORTHRUS_STEPS = 500
CFM_STEPS = 500
```

Recommended longer prototype parameters:

```python
CONTEXT_LENGTH = 512
BLOCK_SIZE = 32
BATCH_SIZE = 1 or 2
NUM_SAMPLES = 30_000
ORTHRUS_STEPS = 3_000
CFM_STEPS = 1_500
```

## Current Status

Implemented:

- Qwen3-0.6B to Orthrus conversion.
- Drafter-only Orthrus training loop.
- CFM drafter and CFM training loop.
- Lossless AR/Orthrus/CFM benchmark harness.
- Kaggle T4 and DataSphere notebooks.
- Compatibility patches for recent PyTorch/Transformers environments.

Known limitations:

- CFM benchmark currently targets greedy `T = 0`.
- The prototype is not trained at Orthrus paper scale.
- T4/eager wall-clock speed is not representative of optimized production
  inference.
- Full sweeps over `K`, CFM jumps, data scale, and objective ablations are still
  future work.

## Citation / Attribution

This project builds on Orthrus. If using the upstream architecture, cite the
Orthrus paper:

```bibtex
@misc{vannguyen2026orthrusmemoryefficientparalleltoken,
      title={Orthrus: Memory-Efficient Parallel Token Generation via Dual-View Diffusion},
      author={Chien Van Nguyen and Chaitra Hegde and Van Cuong Pham and Ryan A. Rossi and Franck Dernoncourt and Thien Huu Nguyen},
      year={2026},
      eprint={2605.12825},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.12825},
}
```

FlowDraft additionally uses the Categorical Flow Maps idea as the motivation for
the CFM drafter objective and inference path.

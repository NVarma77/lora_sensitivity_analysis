# Rank × Numerical Precision in LoRA Fine-Tuning (GH200, FP8)

A controlled study of how training precision (FP32, BF16, FP16, Transformer Engine BF16, and Transformer Engine
FP8) interacts with LoRA rank when fine-tuning **Qwen2.5-1.5B** on **WikiText-103**, run on NVIDIA GH200
nodes (NCSA DeltaAI) with Slurm.

**Short answer:** BF16 and FP16 cost nothing measurable. FP8 costs a small, very stable **+0.009 nats** of
validation loss, and that cost **does not depend on LoRA rank** (r = 8, 16, 32). A pre-registered intervention
shows the gap is not caused by stale FP8 scaling factors. Checkpoint probes suggest that most of the gap comes
from running the **evaluation forward pass in FP8**, not from FP8 training producing worse weights
(4 seeds, see [Results](#results)). FP8 is also slower than TE BF16 here, on 1, 2 and 4 GPUs.

---

## Contents
- [Setup](#setup)
- [Results](#results)
- [Experiments](#experiments)
- [Reproducing](#reproducing)
- [Repository layout](#repository-layout)
- [Methodology notes](#methodology-notes)
- [Limitations](#limitations)
- [Status](#status)

---

## Setup

| | |
|---|---|
| Model | Qwen2.5-1.5B (base), LoRA on attention `q_proj` and `v_proj`, alpha = r, dropout 0 |
| Data | WikiText-103 raw v1, sequence length 512, 20M-token deterministic training prefix |
| Optimizer | AdamW, lr 2e-4, 5% warmup + cosine, global batch 32 (micro 8 × accum 4), clip 1.0 |
| Length | 800 optimizer updates per run |
| Hardware | NVIDIA GH200 (sm_90), NCSA DeltaAI, Slurm |
| Stack | torch 2.10.0+cu129, transformers 4.57.6, peft 0.21.2, Transformer Engine 2.20.2 |

### The five precision policies
In every mode, master weights, gradients of trainable parameters, and AdamW state are FP32. TF32 is off.

| mode | what runs in reduced precision |
|---|---|
| `fp32` | nothing (reference) |
| `bf16` | `torch.autocast(bfloat16)` |
| `fp16` | `torch.autocast(float16)` + dynamic `GradScaler` (init 2^16) |
| `bf16_te` | bf16 autocast, with the 196 decoder projections run by `te.Linear` (FP8 off). **Backend control for FP8.** |
| `fp8_te` | `bf16_te` + TE `DelayedScaling(HYBRID, amax_history_len=16)`. Frozen projection GEMMs run in FP8 (E4M3 forward, E5M2 backward). LoRA A/B, attention, norms, embeddings, lm_head and the loss stay out of FP8. |

Comparing `fp8_te` to `bf16_te` (same kernels, FP8 on/off) isolates the effect of FP8 from the effect of
switching to Transformer Engine. As it turns out, `bf16_te` and `bf16` are identical to within 0.0002 nats.

---

## Results

### 1. Main matrix (X01): 5 modes × 3 ranks × 4 seeds = 60 runs, all completed
Final validation loss gap in nats (mean ± sample sd over 4 paired seeds; positive = worse than the reference).

| gap | r = 8 | r = 16 | r = 32 |
|---|---|---|---|
| `bf16` − `fp32` | +0.0005 ± 0.0001 | +0.0005 ± 0.0001 | +0.0006 ± 0.0002 |
| `fp16` − `fp32` | +0.0000 ± 0.0001 | +0.0000 ± 0.0001 | −0.0000 ± 0.0000 |
| `bf16_te` − `bf16` | −0.0000 ± 0.0002 | −0.0000 ± 0.0001 | −0.0000 ± 0.0002 |
| **`fp8_te` − `bf16_te`** | **+0.0092 ± 0.0005** | **+0.0091 ± 0.0002** | **+0.0087 ± 0.0003** |

- **No rank × precision interaction.** The FP8 gap is flat across ranks, and the seed-to-seed spread is more than 15× smaller than the gap.
- **FP16 needed no loss scaling at all:** 0 skipped updates in 12,000 steps, and the loss scale never left 2^16. The largest unscaled LoRA gradient norm was 0.21.
- Source: `manifests/X01_interaction.md`, `results/x01_summary/seed_summary.md`, figures F1–F4 in `results/figures/`.

### 2. The FP8 gap is not caused by scale staleness (X07, pre-registered)
Before running it, we wrote down two candidate mechanisms (`docs/X07_intervention_plan.md`): M1, delayed-scaling
factors lagging behind the data, and M2, intrinsic FP8 rounding. We predicted M2. Changing the amax history from 16
to 1 or 1024 moved final loss by **< 0.0006 nats**, as M2 predicts. The pre-registered mechanism metric could not
be computed as planned (TE zeroes the latest amax entry on roll), so we used a documented proxy. Under the strict
pre-registered threshold the mechanism check is **inconclusive**; only a post-hoc analysis supports M2.
Source: `results/x07_summary/`.

### 3. Where the FP8 gap comes from (X03/X04 checkpoint probe), 4 seeds
In X01, validation loss for `fp8_te` runs is itself computed with an FP8 forward pass. The probe evaluates the
same saved checkpoints in both TE BF16 and FP8, which separates the two effects (update 800, mean of seeds 0–3):

| | r = 8 | r = 16 | r = 32 |
|---|---|---|---|
| FP8-trained vs BF16-trained weights, **both evaluated in BF16** | +0.0024 ± 0.0008 | +0.0020 ± 0.0013 | +0.0011 ± 0.0007 |
| Same weights, evaluated in FP8 instead of BF16 | +0.008 to +0.013 for every checkpoint and training mode | | |

The X01 logs support this with all 4 seeds. At update 0 the LoRA adapters are zero, so `fp8_te` and `bf16_te`
evaluate the identical base model, and FP8 evaluation is already **+0.0072** worse at every rank, about 80% of the
final gap (+0.0087 to +0.0092). During training the gap stays between +0.009 and +0.010. One caveat: the update-0
eval runs with fresh FP8 scaling history.

**Reading:** FP8 training reaches weights nearly as good as BF16 training. Most of the measured gap is the
cost of running inference in FP8. The FP8 and BF16 LoRA gradients point in nearly the same direction
(cosine 0.95–0.97). Per-layer, an isolated FP8 GEMM has a relative error of about 2.9% (max 5.0%) that does not
change during training, and almost no values overflow or underflow FP8's range (saturation < 3e-5), so the gap
comes from FP8's resolution, not its range. Worse weights account for only 11–20% of the probe's FP8 gap at update 800.
Note that the probe uses its own evaluation batch, so absolute losses differ from X01.
Source: `results/x03x04_probe/job-{3738756,3742761,3738757}/`, summarised in `results/x03_summary/`.

### 4. Speed and memory (X05)
**Single GPU:** at the training microbatch of 8, FP8 is **slower** than TE BF16 (**0.76–0.84×** throughput,
r = 8/16/32). It breaks even at microbatch 16 (0.94–1.02×) and is only faster at microbatch 32 (1.11–1.14×). It
does not reduce peak memory. The likely reason is that FP8 cast and scaling overhead outweighs the faster GEMMs
on small per-GPU work. Source: `results/x05/job-3721439/x05_bench.md`.

**Multi-GPU (DDP, fixed global batch 32 × 512, r16, 3 repeats):**

| mode | 1 GPU tok/s | 2 GPU tok/s (eff.) | 4 GPU tok/s (eff.) | vs TE BF16 (1/2/4) |
|---|---|---|---|---|
| BF16 AMP | 30.3k | 58.7k (97%) | 95.4k (79%) | 1.27 / 1.30 / 1.11× |
| TE BF16 | 23.9k | 45.2k (95%) | 86.1k (90%) | 1.00 |
| TE FP8 | 20.1k | 40.6k (101%) | 75.2k (94%) | 0.84 / 0.90 / 0.87× |

FP8 stays slower than TE BF16 at every GPU count, because the per-GPU microbatch stays at 8. Peak memory is
26.7 GB per GPU everywhere. DDP leaves BF16 training unchanged (final val loss within 0.00025 nats of 1 GPU).
4-GPU throughput varies by about 9% between repeats. Source: `results/x05_ddp/job-3738748/x05_ddp.md`.

### 5. LoRA vs full fine-tuning (X06, 200 updates)
| arm | val loss | Δ vs FP32 | peak memory (GiB) | tokens/s |
|---|---|---|---|---|
| full FT, FP32 | 2.1365 | 0 | 52.2 | 4,381 |
| full FT, BF16 | 2.1378 | +0.0013 | 46.3 | 24,725 |
| LoRA r16, FP32 | 2.1913 | 0 | 29.1 | 6,179 |
| LoRA r16, BF16 | 2.1920 | +0.0007 | 24.8 | 32,625 |

BF16 changes LoRA's weight updates by essentially nothing (ratio to FP32 1.00) but makes full fine-tuning updates
4–6% larger. Source: `results/x06_summary/`.

---

## Experiments

| ID | Question | Status |
|---|---|---|
| X00 | Pilot / recipe check | done |
| X01 | Rank × precision matrix (5 × 3 × 4 seeds) | **done**, 60/60 runs |
| X02 | Is FP8 really used? (profiler traces, layer-error checks) | done |
| X03 | Rank mechanisms: update size, gradient alignment on checkpoints | **done**, 4 seeds, 108 checkpoints |
| X04 | Stability: FP16 loss scaling, FP8 scaling telemetry, per-layer error | **done**, 4 seeds |
| X05 | Throughput / memory; DDP scaling on 1/2/4 GPUs | **done**, single-GPU bench + 27 DDP runs |
| X06 | Full fine-tuning vs LoRA under FP32/BF16 | done |
| X07 | Pre-registered intervention: FP8 amax history 1 / 16 / 1024 | done |

---

## Reproducing

All GPU and model work runs inside a Slurm allocation, never on a login node.

```bash
source scripts/env.sh                         # pinned environment
# or build your own from the prebuilt TE wheel (~5 min):
bash scripts/install_env_from_wheel.sh ~/envs/dipdesk && export DIPDESK_VENV=~/envs/dipdesk

sbatch scripts/repro_check.sbatch             # tests + re-runs two archived runs; PASS if every eval point is within 0.002
```

One run by hand (inside an allocation):
```bash
python src/pilot_runner.py --mode fp8_te --rank 16 --seed 1 --updates 800 \
  --max-train-tokens 20000000 --eval-every 50 --out results/my_runs
```

Full experiments:
| study | command |
|---|---|
| X01 | `sbatch scripts/x01_matrix.sbatch 800 "0 1 2 3" "8 16 32"` |
| X03/X04 | `sbatch scripts/cells_queue.sbatch configs/cells_phaseB_x04_ckpt.txt`, `sbatch scripts/x03x04_seed2.sbatch`, `SEEDS=1 sbatch scripts/ckpt_probe.sbatch` |
| X05 | `sbatch scripts/x05_bench.sbatch`, `sbatch scripts/x05_ddp.sbatch` |
| X06 / X07 | `sbatch scripts/cells_queue.sbatch configs/cells_phaseB_x06.txt` (or `..._x07.txt`) |

Regenerate every table and figure from archived CSVs (no GPU):
```bash
python scripts/build_ledger.py        # manifests/ledger.csv, X01 manifest + interaction table
python scripts/x01_figures.py         # F1–F4
python scripts/x03_x04_analysis.py    # X03/X04 summaries
python scripts/x06_analysis.py
python scripts/x07_analysis.py
python scripts/x05_ddp_analysis.py results/x05_ddp/job-<id>
python scripts/build_release.py       # rebuild release/
```
More detail: `docs/release_code_README.md`.

---

## Repository layout

```
src/
  pilot_runner.py     trainer: LoRA / full FT, 5 precision modes, DDP, checkpoints, FP8 telemetry
  precision.py        the five precision policies
  fp8_backend.py      Transformer Engine swap-in (te.Linear) and FP8 recipe
scripts/              Slurm jobs (*.sbatch) and analysis scripts (x0N_*.py)
configs/              cell lists for batched runs
manifests/            protocol_v1.yaml (frozen protocol), ledger.csv (every run), X01 tables
decisions/            ADRs (trainer choice, FP8 recipe)
docs/                 report draft, X07 pre-registration, precision notes, reference handbook
results/              per-experiment run directories and summaries (config, train/eval CSVs, telemetry)
release/              submission bundle built by scripts/build_release.py
tests/                pytest suite for the precision policies
```

Every run directory holds `config.json`, `run.json`, `precision.json`, `coverage.json`, `param_audit.json`,
`train.csv` and `eval.csv`, plus a code snapshot and `environment.txt` at job level.

---

## Methodology notes
- **Paired seeds.** A seed fixes data order and LoRA initialisation, so gaps are computed within seed before averaging.
- **Backend-matched control.** FP8 is compared to TE BF16, not only to PyTorch BF16.
- **Run ledger.** `manifests/ledger.csv` lists every run, including failed ones with their failure class. Nothing is dropped silently.
- **Pre-registration.** The X07 hypothesis, prediction and decision rule were written before any X07 run; deviations are documented in `results/x07_summary/X07_decision.md`.
- **Frozen protocol.** `manifests/protocol_v1.yaml` records the settings and dataset hashes; decisions are in `decisions/`.

## Limitations
- One model (1.5B parameters), one dataset, 800 updates. The results may not hold at larger scale or longer training.
- LoRA targets only q/v projections; other target sets were not tested.
- One FP8 recipe (TE delayed scaling, HYBRID). Current-scaling and MXFP8 recipes were not tested.
- In DDP, TE amax statistics are per rank (no `fp8_group`), so FP8 results are not bit-equivalent across GPU counts.
- Finding 3 uses one fixed 8×512 probe batch per checkpoint, not the full X01 validation set.

## Status
As of 2026-12-09: all experiments X00–X07 are complete (128 runs, 0 skipped updates, 0 nonfinite gradients).
The report is `docs/report/DipDesk_Precision_LoRA.md`.

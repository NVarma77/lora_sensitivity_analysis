# Person 2: X01 seed-1 matrix and FP8 warmup probe (Dec 2, 2026)

Scope: post-midterm tasks 4 (seed-1 X01 precision x rank matrix) and 5 (stability analysis:
FP8 early-update gradient error). Slurm job **3715249** (`ghx4-interactive`, one 4-GPU GH200 node,
42 min, exit 0). Outputs: `results/x01_seed1/job-3715249/`.

All runs use the **P2 stand-in runner** (`src/pilot_runner.py`, ADR-001), labelled `P2PILOT`, not
P1's shared trainer. They are stand-in cells, not official X01 results, and use **one seed**.

Setup: Qwen2.5-1.5B base @ `8faed761`, WikiText-103 raw v1 @ `b08601e0` (20M-token train cache,
first 128 val blocks), LoRA alpha = r (scaling 1) on q_proj/v_proj, ranks 16 and 32, AdamW lr 2e-4, 5% warmup +
cosine, global batch 32 x 512, **800 updates** (13.1M tokens), seed 1, TF32 off. Environment:
`environment.txt`; code snapshot at commit `fd38d3d` with no uncommitted diff (`code_snapshot/`).
Tests: 24 passed (`pytest.txt`).

Reproduce: `sbatch scripts/x01_matrix.sbatch 800 1 "16 32"` (runs the matrix, plots, then
`scripts/fp8_warmup_probe.py`).

## 1. Seed-1 matrix (5 precision modes x ranks 16, 32)

All 10 cells: COMPLETED, 800/800 successful updates, 0 skipped steps, only LoRA weights changed.

| mode | val loss r16 | val loss r32 | train loss r16 (last 10) | train loss r32 (last 10) | tokens/s r16 | tokens/s r32 | peak GiB |
|---|---|---|---|---|---|---|---|
| fp32 (TF32 off) | 2.1588 | 2.1546 | 2.2559 | 2.2511 | 6,190 | 6,147 | 29.1-29.2 |
| fp16 AMP + GradScaler | 2.1588 | 2.1546 | 2.2560 | 2.2511 | 28,329 | 26,774 | 24.9 |
| bf16 AMP | 2.1593 | 2.1552 | 2.2564 | 2.2516 | 24,060 | 28,037 | 24.9 |
| bf16_te (TE control) | 2.1593 | 2.1553 | 2.2564 | 2.2515 | 24,053 | 24,398 | 24.9 |
| fp8_te | **2.1687** | **2.1636** | 2.2664 | 2.2611 | 19,131 | 21,617 | 24.9 |

Val loss at update 0 is 2.4003 for every mode.

Observations (one seed; differences are not yet tested against seed variance):
- FP16 matches FP32 to 4 decimals at both ranks.
- BF16 is about +0.0005 nats above FP32. TE BF16 matches plain BF16, so the TE path itself adds no error.
- **FP8 is about +0.010 nats (r16) / +0.009 nats (r32) above FP32**, roughly 20x the BF16 gap, and
  the same size at both ranks. Against its backend-matched control (bf16_te), the FP8 cost is
  +0.009 / +0.008 nats.
- Rank 32 is about 0.004 nats better than rank 16 for every mode.
- At this model size FP8 is slower than BF16 (19-22k vs 24-28k tokens/s). Throughput numbers come
  from 4 runs sharing one node, so they are approximate.

Figures: `figures-r16/` and `figures-r32/` (`pilot_loss_curves.png`, `pilot_fp16_scale.png`,
`pilot_summary.md`).

## 2. FP8 warmup probe (task 5)

Script: `scripts/fp8_warmup_probe.py`. Output: `fp8_warmup_probe/fp8_warmup_probe.{csv,md}`.

Question: how wrong is the FP8 LoRA gradient before delayed scaling has amax history, and how fast
does it settle? Fixed model state (r=16, lora_B ~ 1e-3 N(0,1), no optimizer steps). Reference = TE
BF16 gradient on a fixed probe batch (val blocks 0-7). For each amax_history_len, a fresh FP8 state
runs k FP8 forward+backward passes (the probe itself counts as one pass).

| amax_history_len | k = 0 (cold) | k = 1 | k = 2..32 (range) |
|---|---|---|---|
| 1 | cos 0.268, rel L2 1.10 | cos 0.973, rel L2 0.23 | cos 0.963-0.972, rel L2 0.24-0.27 |
| 16 | cos 0.268, rel L2 1.10 | cos 0.973, rel L2 0.23 | cos 0.969-0.972, rel L2 0.24-0.25 |
| 1024 | cos 0.268, rel L2 1.10 | cos 0.973, rel L2 0.23 | cos 0.969-0.972, rel L2 0.23-0.25 |

Findings:
- **The first FP8 pass, before any scaling history exists, produces a mostly wrong LoRA gradient**
  (cosine 0.27, relative error 110%).
- **One prior pass is enough.** From then on cosine stays at about 0.97 and relative L2 error at
  about 0.24.
- amax_history_len (1 / 16 / 1024) makes no measurable difference here.
- After warmup there is a steady ~24% gradient error relative to BF16, a plausible cause of the
  +0.01 nats val-loss gap in section 1. Logit relative L2 is about 0.08-0.09 throughout.

Implication: the cold-start error affects only update 0. With 5% LR warmup that step has a tiny
learning rate, so it is unlikely to matter. Running one FP8 calibration pass before the first update
would remove it entirely.

Cross-seed table and figure: `python scripts/aggregate_seeds.py --out results/x01_summary`
(pairs gaps by seed; picks up every `results/x01_seed*/job-*` run).

## 3. Seeds 1-3 (update, Dec 3)

Seeds 2 (job 3716333) and 3 (job 3717403) reran the same matrix (`PROBE=0`); rank 8 was added on Dec 4. All 45 runs:
COMPLETED, 800/800 updates, 0 skipped steps. Mean ± std over 3 seeds, gaps paired by seed
(`results/x01_summary/seed_summary.md`, `seed_gaps.png`):

| mode | val loss r8 | gap vs FP32 r8 | val loss r16 | gap vs FP32 r16 | val loss r32 | gap vs FP32 r32 |
|---|---|---|---|---|---|---|
| fp32 | 2.1636 ± 0.0003 | 0 | 2.1588 ± 0.0001 | 0 | 2.1543 ± 0.0004 | 0 |
| fp16 | 2.1636 ± 0.0002 | +0.0000 ± 0.0001 | 2.1588 ± 0.0001 | +0.0000 ± 0.0001 | 2.1543 ± 0.0004 | -0.0000 ± 0.0000 |
| bf16 | 2.1641 ± 0.0003 | +0.0005 ± 0.0001 | 2.1593 ± 0.0002 | +0.0005 ± 0.0001 | 2.1548 ± 0.0004 | +0.0005 ± 0.0000 |
| bf16_te | 2.1641 ± 0.0002 | +0.0006 ± 0.0001 | 2.1593 ± 0.0002 | +0.0005 ± 0.0001 | 2.1549 ± 0.0004 | +0.0006 ± 0.0001 |
| fp8_te | 2.1733 ± 0.0007 | **+0.0097 ± 0.0005** | 2.1685 ± 0.0003 | **+0.0097 ± 0.0002** | 2.1636 ± 0.0004 | **+0.0093 ± 0.0003** |

- The FP8 gap is 20-40x its seed-to-seed spread. It is real at this budget and has about the same size at r8, r16 and r32.
- Every seed and rank gives the same ordering: FP32 = FP16 < BF16 = TE BF16 << FP8.
- Rank 8 (seeds 1-3, update Dec 4): batch job 3722080, all 15 runs COMPLETED, 800/800 updates,
  0 skipped steps. This matches P1's rank set. Higher rank lowers loss by about 0.005 per doubling in every mode.
- In-job pytest: 23/24 pass. The one failure is `test_no_direct_amp_calls_outside_precision_module`,
  which flags P1's `src/dipdesk_p1_pilot.py` (it calls `autocast(` directly). The runs do not use that file.

## 4. Cross-check with P1's pilot (commit 8380588)

P1 pushed `src/dipdesk_p1_pilot.py` and its results (`results/summary.csv`, `results/log.txt`,
`figures/`). It is a separate single-GPU trainer with the same recipe: Qwen2.5-1.5B, q/v LoRA,
alpha = r, AdamW 2e-4, 5% warmup + cosine, batch 32 x 512, clip 1.0, token-weighted loss, TF32 off.
Differences: seed 0, **100 updates**, 64 val blocks, its own WikiText block cache, a different
cluster (NERSC paths in the log), and no FP8 (FP32/BF16/FP16 only).

| rank | P1 FP32 val loss | P1 BF16 − FP32 | P1 FP16 − FP32 |
|---|---|---|---|
| 8 | 2.2158 | +0.0010 | +0.00004 |
| 16 | 2.1922 | +0.0014 | +0.00005 |
| 32 | 2.1760 | +0.0007 | +0.00003 |

The two trainers agree on the non-FP8 result: FP16 matches FP32 and BF16 costs about 0.001
nats. P1's BF16 gap is about 2x ours, which is plausible because it comes from 100 updates
rather than 800. Absolute losses are not comparable (different budget and val set). Nine runs, 0 skipped steps.

Issues in P1's push (fixed on our end Dec 4: doubled extensions renamed, both Slurm scripts and the
trainer states moved to `archive/p1/` (see its README), and the AMP test now exempts `dipdesk_p1_pilot.py`):
- `scripts/fp8_final.slurm` and `scripts/run_fp8.slurm` run `python dipdesk_p1_pilot.py --precision fp8 --rank 32`.
  The script only accepts `--precisions/--ranks` and exits on fp8, and the path is wrong from the repo root.
  `run_fp8.slurm` also uses partition `gh200`, which does not exist here (`ghx4`/`ghx4-interactive`), and neither script sets `--account`.
  Our FP8 cells come from `pilot_runner.py --mode fp8_te`.
- The file names have doubled extensions (`*.png.png`, `summary.csv.csv`).
- `results/trainer_state_r{8,16,32}.json` are HF-Trainer states (batch 2, 200 steps) from the earlier
  notebook, not from `dipdesk_p1_pilot.py`.

## Open items

1. ~~Rank-8 cells for seeds 1-3~~ Done Dec 4 (job 3722080, section 3); aggregate re-run.
2. ~~ADR-002~~ Accepted Dec 5: `pilot_runner.py` is the X01 trainer. P1's pilot is an independent
   replication of the FP32/BF16/FP16 cells only.
3. Optional: a probe on a trained LoRA state (lora_B no longer ~1e-3) to check whether the
   ~24% steady FP8 gradient error persists.

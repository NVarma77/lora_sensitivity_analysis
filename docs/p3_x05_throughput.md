# X05: training throughput and memory by precision mode (covering for Person 3)

- Date: 2026-12-03. Run by Person 2 on Person 3's behalf (X05 owner per ADR-001/002); P3 to review.
- Setup: Qwen2.5-1.5B + LoRA (q/v, alpha = r) on WikiText-103, global batch 32 x 512, one GH200 per
  cell, same model/loss/precision code as the X01 cells (`src/pilot_runner.py`, `src/precision.py`).
- Question (handbook H2): does FP8 (TE, delayed scaling) speed up LoRA fine-tuning of a 1.5B model,
  and what do the precision modes cost in memory?

## 1. Preliminary: as-trained numbers from the X01 runs

`python scripts/x05_from_x01.py --out results/x05` -> `results/x05/x05_from_x01.md` (45 runs: r8/r16/r32 x
5 modes x seeds 1-3, 800 updates; median step time after update 20).

| r = 16 | tokens/s | vs FP32 | vs TE BF16 | peak alloc (GB) |
|---|---|---|---|---|
| FP32 | 6,275 +- 66 | 1.00x | 0.26x | 31.3 |
| BF16 AMP | 26,460 +- 2,281 | 4.22x | 1.10x | 26.7 |
| FP16 AMP + GradScaler | 27,777 +- 554 | 4.43x | 1.16x | 26.7 |
| TE BF16 (control) | 24,035 +- 88 | 3.83x | 1.00x | 26.7 |
| TE FP8 | 19,340 +- 875 | 3.08x | **0.80x** | 26.7 |

r = 8 and r = 32 show the same picture (FP8 0.79x and 0.86x of TE BF16). Findings so far:
- **FP8 is 14-20% slower than its backend-matched TE BF16 control**, consistent with the midterm
  profile (GEMM time drops 175 -> 120 ms per update, but cast/transpose/amax kernels and launch
  overhead on LoRA-sized work eat the gain).
- TE's own BF16 path is ~10-15% slower than plain PyTorch BF16 AMP at this size.
- Mixed precision is ~4x faster than FP32 (TF32 off, by protocol).
- **Memory is flat across 16/8-bit modes** (26.7 GB) and only ~15% higher for FP32: the frozen base
  is held in FP32 in every mode (ADR-001 decision 4), so weights + FP32 logits dominate; FP8 saves
  no memory here.

Caveats: 4 cells ran concurrently per node (one per GPU), and the runner syncs once per microbatch
to log the loss; peak memory includes evaluation.

## 2. Isolated benchmark (pending)

`scripts/x05_bench.py` / `scripts/x05_bench.sbatch`: one process per (mode, rank), r = 8/16/32,
2 repeats, microbatch 8/16/32 at fixed global batch (larger GEMMs test whether FP8 catches up),
5 warm-up + 20 timed updates, CUDA-event split of fwd+bwd vs optimizer, no logging syncs, no eval.
Queued as batch job 3721439 (partition ghx4). Results -> `results/x05/job-3721439/x05_bench.md`.

## 3. Not covered yet (rest of P3's scope)
- DDP / multi-GPU scaling (`docs/precision.md` assumes P3's DDP path; the runner is single-GPU).
- Launch/metrics tooling beyond the existing sbatch launchers and CSV/JSON run records.

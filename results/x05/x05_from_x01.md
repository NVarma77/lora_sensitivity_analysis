# X05 (preliminary): throughput and memory from X01 stand-in runs

Source: 45 COMPLETED runs (3715249, 3716333, 3717403, 3722080). Step time = median `step_seconds` after update 20; tokens/s = 32 x 512 / step time. Mean +- sd over seeds (n per cell in brackets).

**As-trained numbers, not an isolated benchmark:** 4 cells ran at once per node (one per GPU) and the runner syncs once per microbatch to log the loss. See `scripts/x05_bench.py` for isolated timing.

## r = 8

| mode | n | step time (s) | tokens/s | vs FP32 | vs TE BF16 | peak alloc (GB) | peak reserved (GB) |
|---|---|---|---|---|---|---|---|
| FP32 | 3 | 2.622 +- 0.036 | 6,249 +- 86 | 1.00x | 0.27x | 31.2 | 34.2 |
| BF16 AMP | 3 | 0.593 +- 0.010 | 27,626 +- 447 | 4.42x | 1.17x | 26.6 | 29.5 |
| FP16 AMP + GradScaler | 3 | 0.632 +- 0.051 | 26,048 +- 2,011 | 4.17x | 1.11x | 26.6 | 29.5 |
| TE BF16 (control) | 3 | 0.697 +- 0.029 | 23,545 +- 1,007 | 3.77x | 1.00x | 26.7 | 29.5 |
| TE FP8 | 3 | 0.886 +- 0.027 | 18,512 +- 554 | 2.96x | 0.79x | 26.7 | 29.7 |

## r = 16

| mode | n | step time (s) | tokens/s | vs FP32 | vs TE BF16 | peak alloc (GB) | peak reserved (GB) |
|---|---|---|---|---|---|---|---|
| FP32 | 3 | 2.611 +- 0.028 | 6,275 +- 66 | 1.00x | 0.26x | 31.3 | 34.3 |
| BF16 AMP | 3 | 0.622 +- 0.055 | 26,460 +- 2,281 | 4.22x | 1.10x | 26.7 | 29.5 |
| FP16 AMP + GradScaler | 3 | 0.590 +- 0.012 | 27,777 +- 554 | 4.43x | 1.16x | 26.7 | 29.5 |
| TE BF16 (control) | 3 | 0.682 +- 0.002 | 24,035 +- 88 | 3.83x | 1.00x | 26.7 | 29.5 |
| TE FP8 | 3 | 0.848 +- 0.038 | 19,340 +- 875 | 3.08x | 0.80x | 26.7 | 29.7 |

## r = 32

| mode | n | step time (s) | tokens/s | vs FP32 | vs TE BF16 | peak alloc (GB) | peak reserved (GB) |
|---|---|---|---|---|---|---|---|
| FP32 | 3 | 2.662 +- 0.021 | 6,155 +- 49 | 1.00x | 0.26x | 31.3 | 34.3 |
| BF16 AMP | 3 | 0.582 +- 0.005 | 28,140 +- 260 | 4.57x | 1.19x | 26.7 | 29.6 |
| FP16 AMP + GradScaler | 3 | 0.603 +- 0.013 | 27,161 +- 575 | 4.41x | 1.14x | 26.7 | 29.6 |
| TE BF16 (control) | 3 | 0.691 +- 0.022 | 23,737 +- 759 | 3.86x | 1.00x | 26.7 | 29.6 |
| TE FP8 | 3 | 0.810 +- 0.072 | 20,320 +- 1,740 | 3.30x | 0.86x | 26.8 | 29.7 |


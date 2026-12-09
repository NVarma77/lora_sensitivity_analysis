# X05: DDP strong scaling (LoRA r16, global batch 32 x 512, micro 8)

Job dir `results/x05_ddp/job-3738748`. Step time = median over updates > 30 of the rank-0 synced update time. Tokens/s for the whole job (all GPUs). Mean +- sd over repeats (n).

| mode | GPUs | n | tokens/s | speed-up vs 1 GPU | efficiency | vs TE BF16 | peak alloc (GB, max over ranks) |
|---|---|---|---|---|---|---|---|
| BF16 AMP | 1 | 3 | 30,300 +- 312 | 1.00x | 100% | 1.27x | 26.7 |
| BF16 AMP | 2 | 3 | 58,726 +- 874 | 1.94x | 97% | 1.30x | 26.7 |
| BF16 AMP | 4 | 3 | 95,416 +- 8,291 | 3.15x | 79% | 1.11x | 26.7 |
| TE BF16 | 1 | 3 | 23,853 +- 230 | 1.00x | 100% | 1.00x | 26.7 |
| TE BF16 | 2 | 3 | 45,230 +- 1,748 | 1.90x | 95% | 1.00x | 26.7 |
| TE BF16 | 4 | 3 | 86,114 +- 8,495 | 3.61x | 90% | 1.00x | 26.7 |
| TE FP8 | 1 | 3 | 20,065 +- 410 | 1.00x | 100% | 0.84x | 26.7 |
| TE FP8 | 2 | 3 | 40,552 +- 652 | 2.02x | 101% | 0.90x | 26.7 |
| TE FP8 | 4 | 3 | 75,219 +- 6,737 | 3.75x | 94% | 0.87x | 26.7 |

## Correctness: does DDP change the training trajectory?

| mode | rep | GPUs | max abs train-loss diff vs 1 GPU | final val loss | val diff vs 1 GPU |
|---|---|---|---|---|---|
| BF16 AMP | 1 | 1 | 0.00e+00 | 2.20525 | +0.00000 |
| BF16 AMP | 2 | 1 | 0.00e+00 | 2.20480 | +0.00000 |
| BF16 AMP | 3 | 1 | 0.00e+00 | 2.20507 | +0.00000 |
| BF16 AMP | 1 | 2 | 7.58e-04 | 2.20513 | -0.00012 |
| BF16 AMP | 2 | 2 | 1.10e-03 | 2.20504 | +0.00024 |
| BF16 AMP | 3 | 2 | 8.46e-04 | 2.20497 | -0.00010 |
| BF16 AMP | 1 | 4 | 9.51e-04 | 2.20501 | -0.00025 |
| BF16 AMP | 2 | 4 | 7.80e-04 | 2.20497 | +0.00016 |
| BF16 AMP | 3 | 4 | 9.20e-04 | 2.20506 | -0.00001 |
| TE BF16 | 1 | 1 | 0.00e+00 | 2.20498 | +0.00000 |
| TE BF16 | 2 | 1 | 0.00e+00 | 2.20496 | +0.00000 |
| TE BF16 | 3 | 1 | 0.00e+00 | 2.20518 | +0.00000 |
| TE BF16 | 1 | 2 | 8.82e-04 | 2.20492 | -0.00006 |
| TE BF16 | 2 | 2 | 7.27e-04 | 2.20503 | +0.00007 |
| TE BF16 | 3 | 2 | 8.97e-04 | 2.20515 | -0.00003 |
| TE BF16 | 1 | 4 | 7.89e-04 | 2.20496 | -0.00002 |
| TE BF16 | 2 | 4 | 8.54e-04 | 2.20490 | -0.00006 |
| TE BF16 | 3 | 4 | 8.69e-04 | 2.20507 | -0.00011 |
| TE FP8 | 1 | 1 | 0.00e+00 | 2.21531 | +0.00000 |
| TE FP8 | 2 | 1 | 0.00e+00 | 2.21391 | +0.00000 |
| TE FP8 | 3 | 1 | 0.00e+00 | 2.21461 | +0.00000 |
| TE FP8 | 1 | 2 | 4.42e-03 | 2.21448 | -0.00083 |
| TE FP8 | 2 | 2 | 3.73e-03 | 2.21453 | +0.00062 |
| TE FP8 | 3 | 2 | 4.42e-03 | 2.21462 | +0.00002 |
| TE FP8 | 1 | 4 | 1.37e-02 | 2.21419 | -0.00112 |
| TE FP8 | 2 | 4 | 1.41e-02 | 2.21420 | +0.00029 |
| TE FP8 | 3 | 4 | 1.40e-02 | 2.21447 | -0.00014 |

Largest |val diff| across GPU counts, BF16 modes: 0.00025 nats (OK, < 0.002).

TE FP8 is excluded from that check on purpose: with no fp8_group, each rank keeps its own delayed-scaling amax history, built from G-times fewer microbatches per update, and ranks > 0 start cold (no eval pass). FP8 numerics therefore depend on G by construction; the FP8 rows show by how much. X05 measures throughput, not FP8 accuracy (that is X01/X07, single GPU).

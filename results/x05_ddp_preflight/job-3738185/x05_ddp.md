# X05: DDP strong scaling (LoRA r16, global batch 32 x 512, micro 8)

Job dir `results/x05_ddp_preflight/job-3738185`. Step time = median over updates > 1 of the rank-0 synced update time. Tokens/s for the whole job (all GPUs). Mean +- sd over repeats (n).

| mode | GPUs | n | tokens/s | speed-up vs 1 GPU | efficiency | vs TE BF16 | peak alloc (GB, max over ranks) |
|---|---|---|---|---|---|---|---|
| BF16 AMP | 1 | 1 | 28,443 +- 0 | 1.00x | 100% | 1.18x | 26.7 |
| BF16 AMP | 2 | 1 | 59,049 +- 0 | 2.08x | 104% | 1.25x | 26.7 |
| BF16 AMP | 4 | 1 | 106,660 +- 0 | 3.75x | 94% | 1.21x | 26.7 |
| TE BF16 | 1 | 1 | 24,203 +- 0 | 1.00x | 100% | 1.00x | 26.7 |
| TE BF16 | 2 | 1 | 47,264 +- 0 | 1.95x | 98% | 1.00x | 26.7 |
| TE BF16 | 4 | 1 | 88,086 +- 0 | 3.64x | 91% | 1.00x | 26.7 |
| TE FP8 | 1 | 1 | 20,048 +- 0 | 1.00x | 100% | 0.83x | 26.7 |
| TE FP8 | 2 | 1 | 40,455 +- 0 | 2.02x | 101% | 0.86x | 26.7 |
| TE FP8 | 4 | 1 | 67,543 +- 0 | 3.37x | 84% | 0.77x | 26.7 |

## Correctness: does DDP change the training trajectory?

| mode | rep | GPUs | max abs train-loss diff vs 1 GPU | final val loss | val diff vs 1 GPU |
|---|---|---|---|---|---|
| BF16 AMP | 1 | 1 | 0.00e+00 | 2.12151 | +0.00000 |
| BF16 AMP | 1 | 2 | 4.94e-04 | 2.12141 | -0.00011 |
| BF16 AMP | 1 | 4 | 3.12e-04 | 2.12149 | -0.00003 |
| TE BF16 | 1 | 1 | 0.00e+00 | 2.12096 | +0.00000 |
| TE BF16 | 1 | 2 | 3.98e-04 | 2.12090 | -0.00006 |
| TE BF16 | 1 | 4 | 2.81e-04 | 2.12085 | -0.00011 |
| TE FP8 | 1 | 1 | 0.00e+00 | 2.12972 | +0.00000 |
| TE FP8 | 1 | 2 | 2.43e-03 | 2.13174 | +0.00203 |
| TE FP8 | 1 | 4 | 1.72e-02 | 2.13545 | +0.00573 |

Largest |val diff| across GPU counts: 0.00573 nats (CHECK: DDP changes the result).

## Problems

- missing or failed: bf16-g1-rep2
- missing or failed: bf16-g1-rep3
- missing or failed: bf16-g2-rep2
- missing or failed: bf16-g2-rep3
- missing or failed: bf16-g4-rep2
- missing or failed: bf16-g4-rep3
- missing or failed: bf16_te-g1-rep2
- missing or failed: bf16_te-g1-rep3
- missing or failed: bf16_te-g2-rep2
- missing or failed: bf16_te-g2-rep3
- missing or failed: bf16_te-g4-rep2
- missing or failed: bf16_te-g4-rep3
- missing or failed: fp8_te-g1-rep2
- missing or failed: fp8_te-g1-rep3
- missing or failed: fp8_te-g2-rep2
- missing or failed: fp8_te-g2-rep3
- missing or failed: fp8_te-g4-rep2
- missing or failed: fp8_te-g4-rep3

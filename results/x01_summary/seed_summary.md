# X01 stand-in: results across seeds

Stand-in runner (ADR-001), not official X01 cells. 800 updates, seeds [1, 2, 3], 30 runs. Values are mean ± sample std over seeds; gaps are paired by seed (positive = worse than the reference).

## Rank 16 (alpha 16)

| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |
|---|---|---|---|---|---|---|
| fp32 | 3 | 2.1588 ± 0.0001 | 0 | -0.0005 ± 0.0001 | 6,263 | 0 |
| bf16 | 3 | 2.1593 ± 0.0002 | +0.0005 ± 0.0001 | +0.0000 ± 0.0001 | 26,441 | 0 |
| fp16 | 3 | 2.1588 ± 0.0001 | +0.0000 ± 0.0001 | -0.0005 ± 0.0002 | 27,751 | 0 |
| bf16_te | 3 | 2.1593 ± 0.0002 | +0.0005 ± 0.0001 | 0 | 24,001 | 0 |
| fp8_te | 3 | 2.1685 ± 0.0003 | +0.0097 ± 0.0002 | +0.0092 ± 0.0002 | 19,291 | 0 |

## Rank 32 (alpha 32)

| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |
|---|---|---|---|---|---|---|
| fp32 | 3 | 2.1543 ± 0.0004 | 0 | -0.0006 ± 0.0001 | 6,143 | 0 |
| bf16 | 3 | 2.1548 ± 0.0004 | +0.0005 ± 0.0000 | -0.0001 ± 0.0000 | 28,097 | 0 |
| fp16 | 3 | 2.1543 ± 0.0004 | -0.0000 ± 0.0000 | -0.0006 ± 0.0001 | 27,133 | 0 |
| bf16_te | 3 | 2.1549 ± 0.0004 | +0.0006 ± 0.0001 | 0 | 23,701 | 0 |
| fp8_te | 3 | 2.1636 ± 0.0004 | +0.0093 ± 0.0003 | +0.0087 ± 0.0004 | 20,290 | 0 |

## Runs used

- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r16-bf16-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r16-bf16_te-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r16-fp16-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r16-fp32-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r16-fp8_te-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r32-bf16-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r32-bf16_te-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r32-fp16-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r32-fp32-s1-g1-3715249`
- `results/x01_seed1/job-3715249/P2PILOT-qwen15b-wt103-r32-fp8_te-s1-g1-3715249`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r16-bf16-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r16-bf16_te-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r16-fp16-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r16-fp32-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r16-fp8_te-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r32-bf16-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r32-bf16_te-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r32-fp16-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r32-fp32-s2-g1-3716333`
- `results/x01_seed2/job-3716333/P2PILOT-qwen15b-wt103-r32-fp8_te-s2-g1-3716333`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r16-bf16-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r16-bf16_te-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r16-fp16-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r16-fp32-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r16-fp8_te-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r32-bf16-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r32-bf16_te-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r32-fp16-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r32-fp32-s3-g1-3717403`
- `results/x01_seed3/job-3717403/P2PILOT-qwen15b-wt103-r32-fp8_te-s3-g1-3717403`

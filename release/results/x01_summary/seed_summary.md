# X01 stand-in: results across seeds

Stand-in runner (ADR-001), not official X01 cells. 800 updates, seeds [0, 1, 2, 3], 60 runs. Values are mean ± sample std over seeds; gaps are paired by seed (positive = worse than the reference).

## Rank 8 (alpha 8)

| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |
|---|---|---|---|---|---|---|
| fp32 | 4 | 2.1636 ± 0.0002 | 0 | -0.0005 ± 0.0001 | 6,266 | 0 |
| bf16 | 4 | 2.1641 ± 0.0002 | +0.0005 ± 0.0001 | +0.0000 ± 0.0002 | 27,434 | 0 |
| fp16 | 4 | 2.1636 ± 0.0002 | +0.0000 ± 0.0001 | -0.0005 ± 0.0001 | 26,406 | 0 |
| bf16_te | 4 | 2.1641 ± 0.0002 | +0.0005 ± 0.0001 | 0 | 22,842 | 0 |
| fp8_te | 4 | 2.1733 ± 0.0006 | +0.0097 ± 0.0004 | +0.0092 ± 0.0005 | 18,133 | 0 |

## Rank 16 (alpha 16)

| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |
|---|---|---|---|---|---|---|
| fp32 | 4 | 2.1588 ± 0.0001 | 0 | -0.0005 ± 0.0001 | 6,256 | 0 |
| bf16 | 4 | 2.1593 ± 0.0001 | +0.0005 ± 0.0001 | +0.0000 ± 0.0001 | 26,273 | 0 |
| fp16 | 4 | 2.1589 ± 0.0001 | +0.0000 ± 0.0001 | -0.0005 ± 0.0001 | 27,618 | 0 |
| bf16_te | 4 | 2.1593 ± 0.0002 | +0.0005 ± 0.0001 | 0 | 23,025 | 0 |
| fp8_te | 4 | 2.1685 ± 0.0002 | +0.0096 ± 0.0002 | +0.0091 ± 0.0002 | 18,338 | 0 |

## Rank 32 (alpha 32)

| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |
|---|---|---|---|---|---|---|
| fp32 | 4 | 2.1544 ± 0.0004 | 0 | -0.0006 ± 0.0001 | 6,148 | 0 |
| bf16 | 4 | 2.1550 ± 0.0004 | +0.0006 ± 0.0002 | +0.0000 ± 0.0002 | 27,762 | 0 |
| fp16 | 4 | 2.1544 ± 0.0004 | -0.0000 ± 0.0000 | -0.0006 ± 0.0001 | 26,241 | 0 |
| bf16_te | 4 | 2.1550 ± 0.0003 | +0.0006 ± 0.0001 | 0 | 23,039 | 0 |
| fp8_te | 4 | 2.1637 ± 0.0004 | +0.0093 ± 0.0003 | +0.0087 ± 0.0003 | 19,623 | 0 |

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
- `results/x01_seed1/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16-s1-g1-3722080`
- `results/x01_seed1/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16_te-s1-g1-3722080`
- `results/x01_seed1/job-3722080/P2PILOT-qwen15b-wt103-r8-fp16-s1-g1-3722080`
- `results/x01_seed1/job-3722080/P2PILOT-qwen15b-wt103-r8-fp32-s1-g1-3722080`
- `results/x01_seed1/job-3722080/P2PILOT-qwen15b-wt103-r8-fp8_te-s1-g1-3722080`
- `results/x01_seed2/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16-s2-g1-3722080`
- `results/x01_seed2/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16_te-s2-g1-3722080`
- `results/x01_seed2/job-3722080/P2PILOT-qwen15b-wt103-r8-fp16-s2-g1-3722080`
- `results/x01_seed2/job-3722080/P2PILOT-qwen15b-wt103-r8-fp32-s2-g1-3722080`
- `results/x01_seed2/job-3722080/P2PILOT-qwen15b-wt103-r8-fp8_te-s2-g1-3722080`
- `results/x01_seed3/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16-s3-g1-3722080`
- `results/x01_seed3/job-3722080/P2PILOT-qwen15b-wt103-r8-bf16_te-s3-g1-3722080`
- `results/x01_seed3/job-3722080/P2PILOT-qwen15b-wt103-r8-fp16-s3-g1-3722080`
- `results/x01_seed3/job-3722080/P2PILOT-qwen15b-wt103-r8-fp32-s3-g1-3722080`
- `results/x01_seed3/job-3722080/P2PILOT-qwen15b-wt103-r8-fp8_te-s3-g1-3722080`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r16-bf16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r16-bf16_te-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r16-fp16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r16-fp32-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r16-fp8_te-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r32-bf16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r32-bf16_te-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r32-fp16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r32-fp32-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r32-fp8_te-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r8-bf16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r8-bf16_te-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r8-fp16-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r8-fp32-s0-g1-3730575`
- `results/x01_seed0/job-3730575/P2PILOT-qwen15b-wt103-r8-fp8_te-s0-g1-3730575`

Not used (failed, other budget, or replaced by a later job):

- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r16-bf16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r16-bf16_te-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r16-fp16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r16-fp32-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r16-fp8_te-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r32-bf16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r32-bf16_te-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r32-fp16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r32-fp32-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r32-fp8_te-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r8-bf16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r8-bf16_te-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r8-fp16-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r8-fp32-s0-g1-3726169` (RUNNING, 800 updates)
- `results/x01_seed0/job-3726169/P2PILOT-qwen15b-wt103-r8-fp8_te-s0-g1-3726169` (RUNNING, 800 updates)

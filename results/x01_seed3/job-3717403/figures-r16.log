# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2877 | 2.1587 | 6,285 | 29.1 | True | `P2PILOT-qwen15b-wt103-r16-fp32-s3-g1-3717403` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2881 | 2.1592 | 26,785 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-bf16-s3-g1-3717403` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2876 | 2.1588 | 27,508 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-fp16-s3-g1-3717403` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2881 | 2.1591 | 24,037 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-bf16_te-s3-g1-3717403` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2980 | 2.1682 | 18,509 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-fp8_te-s3-g1-3717403` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

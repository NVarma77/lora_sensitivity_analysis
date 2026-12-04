# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2827 | 2.1539 | 6,092 | 29.2 | True | `P2PILOT-qwen15b-wt103-r32-fp32-s3-g1-3717403` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2832 | 2.1544 | 27,886 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16-s3-g1-3717403` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2828 | 2.1539 | 26,840 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp16-s3-g1-3717403` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2833 | 2.1545 | 22,903 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16_te-s3-g1-3717403` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2926 | 2.1632 | 18,321 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp8_te-s3-g1-3717403` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

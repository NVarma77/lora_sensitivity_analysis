# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2700 | 2.1546 | 6,165 | 29.2 | True | `P2PILOT-qwen15b-wt103-r32-fp32-s0-g1-3730575` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2707 | 2.1555 | 26,758 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16-s0-g1-3730575` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2700 | 2.1546 | 23,566 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp16-s0-g1-3730575` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2705 | 2.1551 | 21,054 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16_te-s0-g1-3730575` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2797 | 2.1640 | 17,622 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp8_te-s0-g1-3730575` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

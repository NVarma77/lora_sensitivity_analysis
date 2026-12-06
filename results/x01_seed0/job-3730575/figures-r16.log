# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2750 | 2.1589 | 6,236 | 29.1 | True | `P2PILOT-qwen15b-wt103-r16-fp32-s0-g1-3730575` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2753 | 2.1593 | 25,770 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-bf16-s0-g1-3730575` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2750 | 2.1589 | 27,217 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-fp16-s0-g1-3730575` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2754 | 2.1594 | 20,099 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-bf16_te-s0-g1-3730575` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2852 | 2.1684 | 15,477 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-fp8_te-s0-g1-3730575` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.3092 | 2.1589 | 6,315 | 29.1 | True | `P2PILOT-qwen15b-wt103-r16-fp32-s2-g1-3716333` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.3097 | 2.1595 | 28,477 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-bf16-s2-g1-3716333` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.3092 | 2.1589 | 27,417 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-fp16-s2-g1-3716333` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.3098 | 2.1595 | 23,912 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-bf16_te-s2-g1-3716333` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.3192 | 2.1686 | 20,234 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-fp8_te-s2-g1-3716333` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.3049 | 2.1544 | 6,189 | 29.2 | True | `P2PILOT-qwen15b-wt103-r32-fp32-s2-g1-3716333` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.3054 | 2.1549 | 28,367 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16-s2-g1-3716333` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.3049 | 2.1544 | 27,784 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp16-s2-g1-3716333` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.3054 | 2.1550 | 23,802 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-bf16_te-s2-g1-3716333` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.3146 | 2.1640 | 20,932 | 24.9 | True | `P2PILOT-qwen15b-wt103-r32-fp8_te-s2-g1-3716333` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

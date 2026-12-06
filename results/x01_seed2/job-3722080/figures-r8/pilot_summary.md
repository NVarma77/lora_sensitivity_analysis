# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.3141 | 2.1633 | 6,191 | 29.1 | True | `P2PILOT-qwen15b-wt103-r8-fp32-s2-g1-3722080` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.3146 | 2.1638 | 28,001 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-bf16-s2-g1-3722080` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.3141 | 2.1634 | 26,929 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-fp16-s2-g1-3722080` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.3147 | 2.1640 | 24,643 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-bf16_te-s2-g1-3722080` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.3246 | 2.1729 | 17,916 | 24.9 | True | `P2PILOT-qwen15b-wt103-r8-fp8_te-s2-g1-3722080` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

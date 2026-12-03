# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2559 | 2.1588 | 6,190 | 29.1 | True | `P2PILOT-qwen15b-wt103-r16-fp32-s1-g1-3715249` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2564 | 2.1593 | 24,060 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-bf16-s1-g1-3715249` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2560 | 2.1588 | 28,329 | 24.8 | True | `P2PILOT-qwen15b-wt103-r16-fp16-s1-g1-3715249` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2564 | 2.1593 | 24,053 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-bf16_te-s1-g1-3715249` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2664 | 2.1687 | 19,131 | 24.9 | True | `P2PILOT-qwen15b-wt103-r16-fp8_te-s1-g1-3715249` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

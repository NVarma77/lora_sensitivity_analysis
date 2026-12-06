# P2 precision pilots: summary

Stand-in runner (src/pilot_runner.py), not the shared X01 trainer. One seed, short budget: these show the precision switch works on the real model; they are not precision comparisons.

| mode | status | attempted | successful | skipped | final train loss (mean last 10) | final val loss | median tokens/s | peak alloc GiB | only LoRA updated | run id |
|---|---|---|---|---|---|---|---|---|---|---|
| fp32 | COMPLETED | 800 | 800 | 0 | 2.2803 | 2.1637 | 6,355 | 29.1 | True | `P2PILOT-qwen15b-wt103-r8-fp32-s0-g1-3730575` |
| bf16 | COMPLETED | 800 | 800 | 0 | 2.2808 | 2.1643 | 27,014 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-bf16-s0-g1-3730575` |
| fp16 | COMPLETED | 800 | 800 | 0 | 2.2803 | 2.1637 | 27,578 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-fp16-s0-g1-3730575` |
| bf16_te | COMPLETED | 800 | 800 | 0 | 2.2807 | 2.1641 | 20,944 | 24.8 | True | `P2PILOT-qwen15b-wt103-r8-bf16_te-s0-g1-3730575` |
| fp8_te | COMPLETED | 800 | 800 | 0 | 2.2905 | 2.1735 | 16,986 | 24.9 | True | `P2PILOT-qwen15b-wt103-r8-fp8_te-s0-g1-3730575` |

Tokens/s = valid target tokens per effective update / wall step time (updates > 5, includes optimizer and Python overhead, excludes eval). FP32 has TF32 disabled.

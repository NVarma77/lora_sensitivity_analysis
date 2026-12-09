# X07 result: amax history length (pre-registered in docs/X07_intervention_plan.md)

| seed | arm | val loss | control (16) | D | gap vs TE BF16 | control gap | median s | p95 s |
|---|---|---|---|---|---|---|---|---|
| 1 | amax1 | 2.1684 | 2.1687 | -0.0003 | +0.0091 | +0.0094 | 0.0 | 0.0 |
| 1 | amax1024 | 2.1685 | 2.1687 | -0.0003 | +0.0092 | +0.0094 | 0.1668 | 3.0618 |
| 2 | amax1 | 2.1685 | 2.1686 | -0.0001 | +0.0089 | +0.0090 | 0.0 | 0.0 |
| 2 | amax1024 | 2.1680 | 2.1686 | -0.0005 | +0.0085 | +0.0090 | 0.1304 | 3.0629 |

Loss criterion M2 (|D| < 0.002 and gap >= 0.007, both seeds): **True**

Loss criterion M1 (amax1 D <= -0.002, amax1024 D >= +0.002, both seeds): **False**

Mechanism condition (median s_proxy of amax1024 >= 0.25, updates 100-800): **False**

**Decision (pre-registered rule): Fails to distinguish (loss unmoved, but the arms barely changed the scales).**

Post-hoc, NOT pre-registered: frozen base weights have constant amax, so s = 0 for them by
construction (1/3 of rows). Excluding weights (input + grad_output only), median s_proxy of amax1024 =
seed 1: 0.9903, seed 2: 0.9935. Per-tensor medians: input 0.2238/0.2024, grad_output 2.0708/2.0428, weight 0.0/0.0.

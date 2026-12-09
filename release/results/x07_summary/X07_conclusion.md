# X07 conclusion: does the amax history length explain the FP8 gap?

Pre-registration: `docs/X07_intervention_plan.md` (written 2026-12-05, before any X07 run).
Analysis: `scripts/x07_analysis.py` -> `X07_control_vs_intervention.csv`, `X07_decision.md`, `X07_result.png`.
Runs: job 3727458 (X07 arms), X01 jobs 3715249 / 3716333 (control = fp8_te r16 history 16; reference = bf16_te r16), seeds 1 and 2.

## Loss result (primary, as pre-registered)
| seed | history | val loss @800 | D vs history 16 | gap vs TE BF16 |
|---|---|---|---|---|
| 1 | 16 (control) | 2.1687 | — | +0.0094 |
| 1 | 1 | 2.1684 | -0.0003 | +0.0091 |
| 1 | 1024 | 2.1685 | -0.0003 | +0.0092 |
| 2 | 16 (control) | 2.1686 | — | +0.0090 |
| 2 | 1 | 2.1685 | -0.0001 | +0.0089 |
| 2 | 1024 | 2.1680 | -0.0005 | +0.0085 |

All |D| < 0.0006 (pre-registered bound 0.002) and the gap stays >= 0.0085 (bound 0.007) on both seeds.
The M2 loss prediction holds; the M1 pattern (history 1 lowers loss, 1024 raises it) does not appear.

## Mechanism check, with a deviation from the plan
**Deviation.** The planned staleness metric needs the current amax. TE zeroes `amax_history[0]` when it
rolls the history at each scale update, so `amax_latest` was logged as 0 in every row. Instead we use a
proxy built from logged values that are exact: with margin 0, `scale = fmax / max(amax_history)` (verified
on every nonzero row: scale x history max = 448 for E4M3, 57344 for E5M2). In the history-1 arm the scale
therefore tracks the most recent amax, so `s_proxy = |log2(scale_1024 / scale_1)|` at the same seed, update,
layer and tensor. The arms are separate runs, so the proxy also contains trajectory differences.

**Pre-registered rule (median over all logged tensors, updates 100-800):** median s_proxy = 0.167 (seed 1)
and 0.130 (seed 2), below the 0.25 threshold. **By the rule as written, the result is "fails to
distinguish".**

**Post-hoc (not pre-registered) breakdown.** One third of the rows are frozen base-model weights. Their
amax never changes, so s = 0 by construction and they cannot be stale. By tensor:
- weights: 0.00 (both seeds)
- forward inputs: 0.22 / 0.20 (q/v ~0.08, down_proj ~0.95)
- backward grad_output: **2.07 / 2.04**, i.e. the 1024-window scale is ~4x smaller (2 bits of E5M2
  range unused) than the recent-amax scale.
- excluding weights: median 0.99 / 0.99.

So history 1024 did change the scales a lot on the tensors that move, especially gradients
(p95 ~3 bits), and the loss still did not move. This is consistent with M2 (the gap comes from FP8
rounding, not from scale placement), but because the strict rule fails we report it as
"consistent with", not as support.

**Side observation:** in the first ~150 updates the history-1024 seed-1 gap is ~0.002 higher than the
control (0.0118 vs 0.0104 at update 50); it closes by update 200. Single seed, not tested.

## Statement for the report
Changing the FP8 delayed-scaling amax history from 16 to 1 or 1024 changed final validation loss by
< 0.001 nats on two seeds, against a ~0.009 FP8 - BF16 gap. Under the pre-registered decision rule
the scale-change condition was not met (median staleness 0.13-0.17 < 0.25, diluted by frozen weights),
so the test formally fails to distinguish M1 from M2. A post-hoc breakdown shows history 1024 left
gradient scales ~4x smaller with no loss effect, which is consistent with the gap coming from FP8
resolution (M2) rather than scale staleness (M1) in this regime.

Limits: 2 seeds, r16 only, Qwen2.5-1.5B / WikiText-103, 800 updates, delayed scaling only, proxy metric.
The secondary gradient-error probe (X04 checkpoint) was not run.

# X07 intervention plan: FP8 delayed-scaling amax history length (pre-registered)

- Written: 2026-12-05, **before any X07 run started** (X07 runs are 4 of the 17 cells in Slurm job 3727458, still
  pending when this was written, est. start 2026-12-06 13:29). Commit this file before
  the results land so the timestamp can be checked.
- Owner: Person 2 (X07 is joint; ADR-002 runner). Template: handbook §13.5. Handbook outputs:
  this file, `X07_control_vs_intervention.csv`, `X07_result.png`, `X07_conclusion.md`.

## Observed issue (from X01; values in nats of validation loss at update 800)
- TE FP8 is worse than TE BF16 by **+0.0092 ± 0.0002** at r = 16 (seeds 1-3, paired within seed), and
  by +0.0091 / +0.0087 at r = 8 / 32. The gap is flat across rank. BF16, FP16 and TE BF16 are all within
  0.0005 of FP32. Source: `manifests/X01_interaction.md`.
- Fixed-state probe (`docs/p2_x01_seed1.md` §2): after one warm-up pass, the FP8 LoRA gradient has a
  steady relative L2 error of about 0.24 (cosine ~0.97) vs TE BF16. This error was the same for
  amax_history_len 1, 16 and 1024, but only at an *untrained* state (lora_B ~ 1e-3, no updates).

## Rival mechanisms
- **M1, scale staleness:** the gap comes from delayed scaling. The FP8 scale is set from the max |x| over
  the last N steps (amax history), not from the current tensor. When activations or gradients drift during
  training, stale scales saturate (clip) or waste range (underflow), and that error drives the loss gap.
  This depends on N.
- **M2, intrinsic FP8 resolution:** the gap comes from rounding to 3 mantissa bits (E4M3, forward) and 2
  mantissa bits (E5M2, backward). With well-placed scales, this error does not depend on how the scale was
  chosen. It does not depend on N.

## Intervention (one factor)
`--fp8-amax-history-len` changed from the default **16** (control) to **1** (scale follows the
most recent amax, so it is least stale) and **1024** (longest memory, so it is most stale after any
drift). Everything else is identical to the X01 control cells: Qwen2.5-1.5B, WikiText-103, same
20M-token cache, same seed (so the same data order and LoRA init), r = 16, alpha = 16, q/v, AdamW 2e-4, 5% warmup + cosine,
32 x 512, 800 updates (13.1M tokens), HYBRID format, amax_compute_algo max, margin 0, TF32 off, 1 GH200.
- Control: the existing X01 `fp8_te` r16 runs, seeds 1 and 2 (default history 16). Reference: X01 `bf16_te`
  r16 at the same seeds.
- Arms: `results/x07/` runs `X07-amax1-*` and `X07-amax1024-*`, seeds 1 and 2 (`configs/cells_phaseB.txt`).
- Known difference from the control: X07 arms log FP8 scaling metadata every 50 updates
  (`--fp8-log-every 50`). This only reads `fp8_meta`. It does not change the numerics. A per-seed control-vs-arm
  match of the update-0 val loss (identical forward) is checked as a sanity test.

## Measurements
1. **Primary outcome:** final val loss at update 800 (same 128 val blocks as X01), and the paired gap
   `D(arm) = val(arm) - val(control, same seed)`.
2. **Mechanism diagnostic:** from the logged FP8 metadata (`fp8_meta` rows every 50 updates), per tensor
   and update: the scale in use vs the scale the current amax would imply,
   `s = |log2(scale_used / scale_from_current_amax)|`, summarised as the median and 95th percentile over
   tensors. A large `s` means stale scales, which is what M1 needs.
3. **Secondary (if time):** a fixed-checkpoint gradient-error probe on the X04 `fp8_te` r16 checkpoint at
   update 400. Measure the LoRA-gradient relative L2 error vs TE BF16 with history 1 / 16 / 1024 on the same
   batch. This is the handbook's "paired checkpoint input".

## Pre-registered prediction (directional)
**Prediction: M2. The amax history length will not move the FP8 gap.** Specifically, for both seeds:
- |D(amax1)| < 0.002 and |D(amax1024)| < 0.002 nats. That is less than about 20% of the 0.009 FP8 - BF16
  gap, and well above the seed-to-seed sd of the gap (0.0002-0.0006).
- The FP8 - TE BF16 gap stays at or above 0.007 nats in both arms.
- In the secondary probe, the gradient relative L2 error stays within ±0.03 of the history-16 value
  (about 0.24) for both arms.

If M1 were right instead: amax1 lowers val loss vs control (D(amax1) <= -0.002), amax1024 raises it
(D(amax1024) >= +0.002), and the ordering holds on both seeds.

Basis: the fixed-state probe already showed no history-length effect. We don't yet know whether that
holds once the LoRA weights have trained and activations drift, and that is what this tests.

## Decision rule
- **Supports M2 / contradicts M1:** the loss prediction above holds *and* the arms really did change the
  scales. The median `s` must differ between amax1 and amax1024 by at least 0.25 (a factor of about 1.2 in
  scale) over updates 100-800. Without that, the intervention did not change the mechanism.
- **Supports M1:** the M1 pattern holds on both seeds, *and* the arm with larger `s` has the larger gap.
- **Fails to distinguish:** the loss doesn't move but `s` barely differs between arms. That would mean
  amax is stable during training, so history length can't matter. This is reported as a negative result:
  "the scaling recipe is not where the gap comes from, under this training regime".
- **Mixed or not reproducible:** the two seeds disagree in direction. This is reported as such, with no
  mechanism claimed.
Language: "consistent with" unless the decision rule's mechanism condition is met (handbook §13.5).

## Limits stated up front
- Two seeds, one rank (16), one model and dataset, 800 updates. Delayed scaling only (no current or
  block scaling recipes).
- A null result on history length does not rule out other scaling effects (margin, format, per-tensor vs
  block scaling). Those are not tested here.

## Analysis artefacts (to be produced after the runs)
`X07_control_vs_intervention.csv` (seed, arm, val loss by update, D, gap vs BF16, median/p95 `s`),
`X07_result.png` (val-gap curves per arm + `s` over updates), `X07_conclusion.md` (decision per the rule above).

# X06 — Limited full fine-tuning control: results and limits

**Question (handbook X06):** do the precision effects we see with LoRA also appear in ordinary full fine-tuning?

**Runs** (job 3727458, `results/x06/`, config in `X06_ft_config.yaml`): Qwen2.5-1.5B, wikitext-103, seed 1,
global batch 32 × 512, AdamW, 5% warmup + cosine, clip 1.0, 200 successful updates, same data order
(identical first-batch SHA-256 in all four runs) and the same evaluation function (128 val blocks).
- Full FT, FP32 and BF16 autocast (FP32 master weights), lr 1e-5. All 1,543,714,304 parameters were trainable,
  and all 338 tensors changed (`param_audit.json`).
- LoRA r16 on q/v, FP32 and BF16, lr 2e-4 (the X01 LoRA LR). Only the 2,179,072 LoRA weights changed.

Handbook procedure: (1) memory estimate and measurement: `X06_ft_memory.csv`. (3) gradient coverage: the
parameter audit. (4) smoke: a **4-update** BF16 full-FT smoke (Phase A jobs 3726496/3737973, `results/smoke_phaseA/*/full_bf16`), shorter than the handbook's 30 updates (deviation). The 200-update runs then served as the integration test. (5)–(7) are
below. Every run finished with 200/200 updates, 0 skipped and 0 nonfinite.

## Results

| arm | val loss @200 | BF16 − FP32 | peak alloc (GiB) | tokens/s (median step) |
|---|---|---|---|---|
| full FT FP32 | 2.1365 | — | 52.2 | 4,381 |
| full FT BF16 | 2.1378 | +0.0013 | 46.3 | 24,725 |
| LoRA r16 FP32 | 2.1913 | — | 29.1 | 6,179 |
| LoRA r16 BF16 | 2.1920 | +0.0007 | 24.8 | 32,625 |

Starting val loss: 2.3997 for every arm.

1. **The precision effect is small for both methods.** BF16 − FP32 is +0.0013 nats for full FT and +0.0007 for
   LoRA (one seed each). The LoRA value matches X01 at 800 updates (BF16 about +0.0005–0.001; seed std ≤ 0.0003).
   With one seed we cannot say whether full FT is more precision-sensitive than LoRA. The difference
   (0.0006) is about two X01 seed standard deviations.
2. **Weight-space update (panel c, `X06_update_space.csv`).** On the shared q_proj/v_proj axes, BF16 full FT moves
   the weights consistently further than FP32 full FT: median ‖ΔW‖/‖W0‖ ratio 1.04 (q) and 1.06 (v), and above 1
   in every layer (range 1.02–1.08). For LoRA, BF16 and FP32 update norms match (ratio 1.00, range 0.98–1.01).
   This is the one place where precision acts differently by method. It is observational (single seed, final
   checkpoint only). A likely cause is BF16 gradient noise passing through Adam's per-coordinate
   normalization into all 1.5B coordinates, but this is **not tested**.
3. **Method comparison (not a quality ranking).** After 200 updates, full FT is 0.055 nats lower than LoRA. Its
   relative update per weight is 2–12× smaller than LoRA's, but it spreads over every weight (and every
   projection type), while LoRA concentrates on q/v.
4. **Memory and speed.** Full FT FP32 needs 52 GiB peak (static weights + grads + AdamW ≈ 23 GiB, the rest is
   activations and workspace). It fits one 96 GB GH200 without activation checkpointing or a smaller microbatch.
   BF16 speeds up full FT 5.6× and LoRA 5.3× per step against FP32, because TF32 is off (ADR-002 decision 5),
   so FP32 runs true-FP32 GEMMs.

## Limits

- **One seed, 200 updates.** Short-budget controls, not best-model results. Quality differences under 0.001 are
  within seed noise. No paired seed was run.
- **LRs differ by method** (1e-5 vs 2e-4). The full-FT LR was chosen before seeing results and was **not
  tuned**. Under another LR, or a longer budget, the method gap could change in either direction.
- **No FP8 full FT.** FP8 sensitivity of full FT cannot be inferred from FP8 LoRA (handbook caution).
- **Update space at update 200 only.** No intermediate full-FT checkpoints were saved, so no trajectory.
- **Memory is single-GPU, microbatch 8.** The static estimate assumes FP32 master weights plus two FP32 Adam
  moments. Activations were not measured separately; that column is peak minus static.
- **Wall time includes evaluation** (9 evals of 128 blocks), and FP32 evaluation is slower. Tokens/s uses the
  median training step after 20 updates.

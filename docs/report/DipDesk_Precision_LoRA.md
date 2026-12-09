# Rank and Numerical Precision in LoRA Fine-Tuning on GH200: A Controlled Study

**Team DipDesk:** [Person 1], [Person 2], [Person 3] · [Course / venue] · Version of 2026-12-09, for submission 2026-12-10

> Every number here comes from a file listed in the evidence map (`docs/report/evidence_map.csv`).

## Abstract

We ask whether the numerical precision used to train LoRA adapters interacts with adapter rank. All runs use one
workload: Qwen2.5-1.5B with LoRA on the attention q/v projections, 800 AdamW updates of next-token training on
WikiText-103, on NVIDIA GH200 (NCSA DeltaAI). We cross five precision policies (FP32, BF16 autocast, FP16
autocast with dynamic loss scaling, Transformer Engine (TE) BF16, and TE FP8 with delayed scaling) with ranks
8, 16 and 32. Each of the 15 cells has 4 paired seeds, 60 runs in all, every one completed. BF16 and FP16 match
FP32 to within 0.0006 nats of validation loss. TE FP8 is worse by a consistent +0.0087 to +0.0092 nats against
the backend-matched TE BF16 control. That gap does not change with rank (seed sd ≤ 0.0005), so we find **no
rank × precision interaction**. FP16 never skipped an update, and its loss scale never moved from 2^16. A
pre-registered intervention changed the FP8 amax-history length from 16 to 1 or 1024 and moved final loss by
less than 0.001 nats. This fits the view that the gap comes from FP8 rounding and not from scale staleness, but
the pre-registered test was formally inconclusive. Fixed-checkpoint probes (4 seeds) show that most of the
gap is the FP8 forward pass used at evaluation: FP8-trained weights evaluated in BF16 are only +0.001 to
+0.002 nats worse than BF16-trained weights, while evaluating any checkpoint in FP8 adds +0.008 to +0.013. At the default microbatch of 8, FP8 is 0.76–0.84× the
throughput of TE BF16 on one GPU. It is faster only at microbatch 32 (1.11–1.14×). With data parallelism at a
fixed global batch (1/2/4 GPUs), FP8 stays at 0.84–0.90× TE BF16 at every GPU count. A 200-update full
fine-tuning control shows a BF16 − FP32 gap of the same small size as LoRA (+0.0013 vs +0.0007 nats, one seed).

## 1. Introduction

LoRA [R01] trains a low-rank update ΔW = (α/r)·B·A next to a frozen weight W0. Low-precision training, meaning
BF16/FP16 autocast and FP8 GEMMs through Transformer Engine [R04, R05], promises speed and memory savings. For
LoRA the trainable state is small and the adapter GEMMs are thin. FP8 cast and scaling overheads can therefore
cancel the GEMM speedup [R16], and stability effects of reduced precision can depend on seed and setup [R17].
Our question is narrower than either prior work. Under a controlled protocol (same data order, initialization,
global batch and evaluation), **does the precision policy change LoRA fine-tuning quality, and does that change
depend on rank?** We add numerical diagnostics at fixed checkpoints, an intervention, a data-parallel scaling
benchmark, and a short full fine-tuning control.

## 2. Related work

- **LoRA** [R01] and the PEFT implementation [R06]: zero-initialized B, so ΔW = 0 at the start, and α/r
  scaling. We set α = r, which makes α/r = 1 at every rank.
- **FALQON** [R16] studies low-bit floating-point LoRA fine-tuning. It reports that FP8 speedups shrink on
  low-dimensional LoRA paths and proposes ways to reduce that overhead. Our throughput results (§4.4, §4.5) agree in
  direction. We use stock TE and claim no new speedup method.
- **Lee et al.** [R17] quantify how reduced precision affects LLM training stability across seeds and learning
  rates. That motivates our paired multi-seed design and failure-aware ledger. We study fine-tuning, not
  pretraining, and only up to 800 updates.
- **FP8 formats and FP8 LLM training.** Micikevicius et al. [R20] define the E4M3/E5M2 formats and per-tensor
  scaling that TE implements. Peng et al. (FP8-LM) [R21] and Perez et al. [R22] train LLMs with FP8 GEMMs (and,
  in FP8-LM, FP8 gradients and optimizer state) and report loss parity with BF16 in pretraining. Fishman et al.
  [R23] show that FP8 instabilities can appear only late in trillion-token runs, driven by activation outliers
  that delayed scaling handles poorly. Wang et al. (InfiR2) [R24] give an FP8 recipe for continual pretraining
  and supervised fine-tuning with near-identical loss to BF16. These studies train or fine-tune all weights
  at large scale and focus on throughput and parity. None crosses precision with LoRA rank, and none
  separates FP8 evaluation error from FP8 training error, which §5.1 does.
- **Quantized-base LoRA.** QLoRA [R25] stores the frozen base in 4-bit NF4 and computes in BF16. It is a
  memory method: the base model is dequantized for each GEMM. Our FP8 setting instead runs the frozen-base
  GEMMs in FP8 and keeps FP32 master weights, so its question is accuracy and speed, not memory.
- **LoRA rank studies.** Recent work revisits how much rank LoRA needs [R26], with results that depend on the
  task. We use rank only as the factor that might interact with precision and make no claim about the best rank.
- Literature search updated 2026-12-09 (arXiv and web search for FP8 LoRA, FP8 LLM training, delayed-scaling
  stability and LoRA rank, 2023–2026). We found no prior study of a rank × precision interaction for LoRA.

## 3. Methods

**Model and data.** Qwen/Qwen2.5-1.5B @ `8faed761` [R12], loaded in FP32 (stored in BF16). WikiText-103-raw-v1
@ `b08601e0` [R13, R18]. Training data is the first 20M tokens of the training split in article order, with EOS
between articles, packed into 512-token blocks. Validation uses the first 128 validation blocks (65,408 target
tokens). Tokenized-data SHA-256 values are in `manifests/protocol_v1.yaml`. No test split was used.

**LoRA.** Rank r ∈ {8, 16, 32}, α = r, dropout 0, targets q_proj and v_proj in all 28 layers (PEFT default
init). That gives 1.09M, 2.18M and 4.36M trainable parameters at r = 8/16/32. A per-run parameter audit
confirms that only LoRA tensors change and no frozen tensor receives a gradient.

**Training.** Global batch 32 × 512 (microbatch 8, accumulation 4). 800 successful AdamW updates at lr 2e-4
with 5% linear warmup then cosine decay, clip 1.0 and weight decay 0. Validation every 50 updates. Loss is
token-summed FP32 next-token NLL. Paired design: within a seed, every precision and rank sees the same batch
order and the same LoRA A initialization.

**Precision policies** (`src/precision.py`, `src/fp8_backend.py`). Master weights and AdamW state are FP32 in
every mode, and TF32 is off.
- *FP32*: no autocast. GEMMs run in full FP32.
- *BF16*: `torch.autocast(bfloat16)`, eager PyTorch.
- *FP16*: `torch.autocast(float16)` plus `GradScaler` [R09] (init 2^16, growth ×2 every 2000 steps, backoff 0.5).
  Unscale happens once after accumulation, then clipping.
- *TE BF16* (control): the same model with the 196 decoder nn.Linear layers replaced by `te.Linear` (PEFT dispatches LoRA onto TE layers [R07]), FP8 off.
  This separates the backend change from the format change.
- *TE FP8*: TE BF16 plus `te.autocast` with `DelayedScaling(HYBRID: E4M3 forward, E5M2 backward,
  amax_history_len=16, max, margin 0)`. FP8 covers the 196 frozen decoder GEMMs. LoRA A/B, attention, norms,
  embeddings, the (tied) lm_head and the loss stay in BF16/FP32. Profiler traces confirm FP8 GEMM kernels on
  GH200 (X02: 1,556 FP8 GEMM launches per update, none in the TE BF16 control).

**Failure policy.** Nonfinite gradients are skipped and logged in all modes. A run is `FAILED_NUMERICAL` after
50 consecutive skips or a nonfinite validation loss. The attempt budget is 1.25 × updates. Every run is listed
in `manifests/ledger.csv`. **Environment:** DeltaAI GH200 (96 GB HBM per GPU) [R15], torch 2.10.0+cu129, transformers
4.57.6, peft 0.21.2, TE 2.20.2, cuDNN 9.27. Each job directory holds `environment.txt` and a code snapshot.

**Studies.** X01 core matrix (5 policies × 3 ranks × seeds 0–3). X02 FP8 validity. X03 rank-linked mechanisms
and X04 range diagnostics (fixed-checkpoint probes). X05 1/2/4-GPU DDP scaling. X06 full-FT control. X07
pre-registered intervention.

## 4. Results

### 4.1 Precision changes convergence only for FP8 (F1)

![F1](../../results/figures/F1_loss_curves_r16.png)

At r = 16, the FP32, BF16, FP16 and TE BF16 validation curves overlap for all 800 updates. TE FP8 starts higher
(2.4075 vs 2.3997 before any update) and stays about 0.01 nats above the others throughout. Its training-loss
band overlaps the others: the per-batch noise (about ±0.05) is larger than the gap.

### 4.2 No rank × precision interaction (F2, F3)

![F2](../../results/figures/F2_heatmap.png)
![F3](../../results/figures/F3_fp8_interaction.png)

Paired gaps in final validation loss (mean ± sample sd, n = 4 seeds; `manifests/X01_interaction.md`):

| gap (nats) | r = 8 | r = 16 | r = 32 |
|---|---|---|---|
| TE FP8 − TE BF16 | +0.0092 ± 0.0005 | +0.0091 ± 0.0002 | +0.0087 ± 0.0003 |
| BF16 − FP32 | +0.0005 ± 0.0001 | +0.0005 ± 0.0001 | +0.0006 ± 0.0002 |
| FP16 − FP32 | +0.0000 ± 0.0001 | +0.0000 ± 0.0001 | −0.0000 ± 0.0000 |
| TE BF16 − BF16 (backend) | −0.0000 ± 0.0002 | −0.0000 ± 0.0001 | −0.0000 ± 0.0002 |

Rank has a large main effect (r=32 is about 0.009 nats better than r=8 in every mode). The FP8 penalty is
the same at every rank: the r=8 → r=32 change of −0.0005 is about one seed sd. Swapping the eager backend
for TE leaves loss unchanged, so the whole FP8 effect comes from the FP8 format, not the TE backend. FP16
matches FP32 to within 0.0001 nats.

### 4.3 Numerical failures: none

All 60 X01 runs and all 17 auxiliary runs (9 X04CKPT, 4 X06, 4 X07) **COMPLETED**: 800/800 updates (200 for X06), no
skipped updates, no nonfinite gradients. In 15 FP16 runs (12,000 attempted steps), `GradScaler` never changed
its scale from 65,536. The largest scaled gradient norm was 13,780, below the FP16 maximum of 65,504 even if
the whole norm sat in a single element (F7a). In this workload FP16 has no range problem to fix.

### 4.4 Throughput and memory (F4, X05 single-GPU benchmark)

![F4](../../results/figures/F4_efficiency.png)

Isolated single-GPU benchmark (`results/x05/job-3721439/x05_bench.md`, 2 repeats, median step):

| r=16 | micro 8 tok/s | micro 16 | micro 32 |
|---|---|---|---|
| FP32 | 6,362 | 6,655 | OOM |
| BF16 | 32,044 | 36,113 | 36,814 |
| TE BF16 | 23,944 | 35,066 | 35,966 |
| TE FP8 | 18,246 (0.76× TE BF16) | 35,610 (1.02×) | 40,311 (1.12×) |

At the X01 microbatch of 8, FP8 is the slowest low-precision mode: per-tensor cast, transpose and
amax/scale kernels cost more than the faster FP8 GEMMs on 8×512-token work. The ranking flips as the
microbatch grows (micro 32: FP8 1.11–1.14× TE BF16 at r = 8/16/32). FP8 does not reduce peak memory (24.9 vs 24.8 GiB). Frozen
weights stay as FP32 masters, and the FP8 copies are transient. FP32 runs at about 0.2× BF16 speed because
TF32 is off.

### 4.5 Data-parallel scaling (F5, X05)

![F5](../../results/x05_ddp/job-3738748/x05_ddp.png)

Job 3738748 (one exclusive 4×GH200 node) ran BF16 autocast, TE BF16 and TE FP8 at r = 16 on 1, 2 and 4 GPUs
with DDP [R08]. The global batch is fixed at 32 × 512 tokens (microbatch 8, gradient accumulation 4/2/1), and each
run has 150 updates and 3 interleaved repeats, 27 runs in all. All 27 runs completed with no skipped updates.
Step time is the median of the rank-0 synchronized update time over updates after 30. Speed-up is
S(N) = tok/s(N) / tok/s(1), and efficiency is E(N) = S(N) / N (`results/x05_ddp/job-3738748/x05_ddp.md`).

| mode | 1 GPU tok/s | 2 GPU tok/s (S, E) | 4 GPU tok/s (S, E) | vs TE BF16 (1/2/4 GPU) |
|---|---|---|---|---|
| BF16 AMP | 30,300 ± 312 | 58,726 ± 874 (1.94×, 97%) | 95,416 ± 8,291 (3.15×, 79%) | 1.27 / 1.30 / 1.11× |
| TE BF16 | 23,853 ± 230 | 45,230 ± 1,748 (1.90×, 95%) | 86,114 ± 8,495 (3.61×, 90%) | 1.00 |
| TE FP8 | 20,065 ± 410 | 40,552 ± 652 (2.02×, 101%) | 75,219 ± 6,737 (3.75×, 94%) | 0.84 / 0.90 / 0.87× |

(mean ± sd over 3 repeats)

- **FP8 does not become faster than BF16 at any GPU count.** At a fixed global batch the per-GPU microbatch
  stays 8, so FP8 keeps the same per-step cast and scaling overhead it has on one GPU (§4.4). It stays at
  0.84–0.90× TE BF16.
- All modes scale well to 2 GPUs (E ≥ 95%). At 4 GPUs, eager BF16 drops to 79%, while TE BF16 and FP8 keep
  90–94%. Their slower per-GPU compute hides more of the gradient all-reduce. The 4-GPU rows vary by about 9%
  between repeats, so we read the 4-GPU efficiency ranking as indicative only. FP8 scaling slightly better
  than TE BF16 does not offset its lower base throughput.
- Peak allocated memory per GPU is 26.7 GB (24.9 GiB) in every configuration. The adapter gradients are small
  (2.18M parameters), so DDP buckets add nothing measurable, and FP8 does not reduce memory (§4.4).
- **DDP does not change BF16 training.** For both BF16 modes the final validation loss at 2 and 4 GPUs is within
  0.00025 nats of the 1-GPU run of the same repeat, and the training loss is within 1.1×10⁻³ at every update. This is
  consistent with reduction-order rounding only. DDP gradient parity was also checked before the run (smoke
  job 3737973, ddp2 PASS; preflight job 3738185, 9/9 PASS).
- FP8 is excluded from that check on purpose. Without an `fp8_group`, TE keeps a delayed-scaling amax history
  per rank, built from fewer microbatches per update, so FP8 numerics depend on the GPU count by construction.
  The FP8 val-loss differences across GPU counts are at most 0.0011 nats, about 10% of the FP8 gap. X05
  measures throughput; FP8 accuracy comes from single-GPU X01, X03/X04 and X07.

### 4.6 Full fine-tuning control (F9, X06)

![F9](../../results/x06_summary/X06_method_comparison.png)

One seed, 200 updates. Full FT at lr 1e-5 vs LoRA r16 at lr 2e-4, same data and evaluation.

| arm | val loss @200 | BF16 − FP32 | peak alloc GiB | tok/s |
|---|---|---|---|---|
| full FT FP32 | 2.1365 | — | 52.2 | 4,381 |
| full FT BF16 | 2.1378 | +0.0013 | 46.3 | 24,725 |
| LoRA r16 FP32 | 2.1913 | — | 29.1 | 6,179 |
| LoRA r16 BF16 | 2.1920 | +0.0007 | 24.8 | 32,625 |

The BF16 penalty is small for both methods. On the shared q/v weight axes, BF16 full FT moves weights 2–8% further
than FP32 in every layer. LoRA's BF16 and FP32 update norms match (ratio 0.98–1.01). This is single-seed and
observational (`results/x06_summary/X06_limits.md`). Full FT reaching lower loss in 200 updates is not a
quality ranking, because the learning rates differ and were not tuned.

## 5. Mechanisms

### 5.1 Where does the FP8 gap come from? (X03, X04 fixed-checkpoint probes, F6–F8)

Design (`scripts/ckpt_probe.py`): checkpoints at updates 0/100/400/800 for r = 8/16/32 (seeds 0–3 trained in
TE BF16 and TE FP8; seed 1 also in FP16; 108 checkpoints). TE BF16 and TE FP8 are evaluated at **identical
parameters** on one fixed 8×512 validation batch, with no optimizer step and an FP8 amax history refreshed
with 16 warmup passes. We measure: (i) isolated FP8 GEMM error for every te.Linear (F6); (ii) the fraction of
E4M3/E5M2 values saturated, in the top binade, or underflowing, using the scale in effect (F7); (iii) the
W-space gradient G = (α/r)(∇B·A + B·∇A) on layers 0/14/27 q/v, compared by cosine and by relative error
normalized by ‖ΔW‖ and ‖W0‖ (F8). Rows aggregate with `scripts/x03_x04_analysis.py`.

Already measured from training logs:
- ‖ΔW‖/‖W0‖ grows with rank at every checkpoint (u800 median: 0.026 / 0.031 / 0.035 for r = 8/16/32), and
  training precision barely changes it (FP8 at most 2.5% larger). If FP8 noise were a fixed absolute size, the
  bigger updates at higher rank would dilute it. The flat loss gap in §4.2 argues against that mattering here.
- FP8 scaling telemetry (2,709 cast-tensor rows on layers 0/7/14/21/27): scale × window amax equals the format
  maximum in 2,592 rows. It is below the maximum in 117 rows, where a large amax had just left the window, and
  never above it. So in the logged window no value exceeded the representable range (F7b).

Probe results (4 seeds, one fixed 8×512 batch; jobs 3738756, 3742761, 3738757, merged with the later job winning;
`results/x03_summary/X03_network.csv`, `X03_numbers.md`, `results/x04_summary/X04_numbers.md`):

- **Most of the X01 FP8 gap comes from running evaluation in FP8, not from worse weights.** X01 validation
  for `fp8_te` runs under the FP8 forward context. At identical parameters, an FP8 forward pass adds
  +0.008 to +0.013 nats (4-seed means) on every checkpoint, including the untrained u0 model (+0.011 to +0.012)
  and BF16-trained checkpoints. Evaluated in BF16, FP8-trained weights at u800 are only +0.0024 / +0.0020 /
  +0.0011 (r = 8/16/32) worse than BF16-trained weights, i.e. 11–20% of the probe's total FP8-vs-BF16 gap. The X01 eval logs agree: at update 0 (B = 0, same base
  model) the fp8_te − bf16_te gap is already +0.0072 at every rank (n = 4), about 80% of the final gap.

  | rank | weights (FP8- vs BF16-trained, BF16 eval) | FP8 eval of BF16-trained ckpt | FP8 eval of FP8-trained ckpt |
  |---|---|---|---|
  | 8 | +0.0024 ± 0.0008 | +0.0116 ± 0.0027 | +0.0104 ± 0.0024 |
  | 16 | +0.0020 ± 0.0013 | +0.0131 ± 0.0011 | +0.0079 ± 0.0022 |
  | 32 | +0.0011 ± 0.0007 | +0.0085 ± 0.0022 | +0.0085 ± 0.0010 |
  (u800, mean ± sd over seeds 0–3; the weight effect is positive in all 12 seed × rank pairs, range +0.0006 to +0.0033)

- **F6 (GEMM error):** isolated FP8 GEMM relative error is a median of 2.9%, at most 5.0% (layer 16 o_proj),
  and it stays the same from u0 to u800. So the error is a property of the base model's activations and
  weights, not something that builds up during training.
- **F7 (range use):** saturation ≤ 2.7×10⁻⁵ for every tensor class. Median underflow is 4.5×10⁻⁴ for inputs
  and ≤ 6×10⁻⁵ for weights; grad_output underflow is at most 1.8×10⁻³. Range overflow does not explain the gap.
- **F8 (gradient alignment):** FP8 and BF16 W-space gradients at identical parameters have cosine 0.96–0.97.
  Relative error grows from about 0.23–0.24 (u0) to 0.28–0.30 (u800), and it has no consistent rank trend
  (u800 medians: r8 0.30, r16 0.28, r32 0.30; per-seed orderings disagree). Error relative to ‖ΔW‖ is
  0.54–0.68% at u800 for all ranks. This fits
  the flat rank × precision interaction in §4.2.
- No nonfinite LoRA gradients in either precision. FP16 had 0 skips; its loss scale stayed constant at 65536.

Interpretation: FP8 *training* costs about 0.001–0.002 nats here (at most 0.0033 in any single run). The means
fall r8 > r16 > r32, but r8 and r16 overlap within one seed sd, so we do not claim a rank trend. The headline +0.009 mostly measures
FP8 *inference* error of the frozen base model. Whether that counts depends on whether deployment runs in FP8.

### 5.2 Intervention: amax history length (X07)

Pre-registered in `docs/X07_intervention_plan.md` before any run. Hypotheses: M1, scale staleness from the
delayed-scaling window causes the gap; M2, the gap is intrinsic FP8 rounding. Test: amax_history_len 1 or 1024
vs the default 16 (fp8_te, r16, seeds 1–2). Result: final loss moved by less than 0.0006 nats in every arm,
against the pre-registered bound of 0.002. The gap stayed at or above 0.0085 (bound 0.007). The M2 loss
prediction holds. The pre-registered mechanism metric could not be computed as planned: TE zeroes the current
amax slot when it rolls the history. Under the replacement proxy, the decision rule reads "fails to
distinguish" (median 0.13–0.17 < 0.25). A post-hoc breakdown shows that history 1024 left grad_output scales
about 4× (2 bits) smaller than recent amax with no loss effect. This is **consistent with M2**, not proof
of it (`results/x07_summary/X07_conclusion.md`).

## 6. Limitations

- One model (Qwen2.5-1.5B), one corpus (WikiText-103, with possible pretraining overlap), one task type
  (causal LM). No instruction tuning, and no generalization claim beyond this.
- 4 seeds for X01 and for the checkpoint probes (one fixed 8×512 batch per checkpoint). Single seed for X06.
  Two seeds for X07.
- 800 updates for X01 and 200 for X06. A longer budget could change the size of the gaps.
- FP8 covers only the frozen decoder GEMMs (196 te.Linear). LoRA adapter GEMMs, attention and lm_head are not
  FP8. Only delayed scaling was tested (no current/block scaling, no TorchAO [R11]).
- TE BF16 vs eager BF16 differ by backend. We show their loss is equal, but kernel-level differences still exist.
- Throughput depends on microbatch and GH200 specifics. X01 timing ran 4 jobs per node, so isolated timings
  come from the X05 bench.
- TE internal state is partly unobservable: amax_latest is zeroed on roll, and the timing of scale updates
  within an iteration is inferred, not read. The probe therefore reports range use at the scale both before and
  after the probe pass.
- Full FT LR was not tuned. FP8 full FT was not run.

## 7. Conclusion

In this workload BF16 and FP16 are effectively lossless relative to FP32 for LoRA, at about 5× the speed. TE
FP8 with delayed scaling costs about 0.009 nats at every rank, with no rank interaction. Changing the scaling
history does not remove the cost. Most of that cost is FP8 *evaluation* of the frozen base model; the weights
FP8 training produces are only 0.001–0.002 nats worse when evaluated in BF16. At the default microbatch FP8 is also slower than BF16, so here it is not
worth using for LoRA fine-tuning at this size unless per-GPU work is large. Data parallelism does not change
that: with a fixed global batch, FP8 stays at 0.84–0.90× TE BF16 on 1, 2 and 4 GPUs. DDP itself leaves BF16
training unchanged (≤ 0.00025 nats) and scales at 90–97% efficiency except eager BF16 on 4 GPUs (79%).

## Reproducibility appendix

- Protocol: `manifests/protocol_v1.yaml`. Run ledger: `manifests/ledger.csv` (all attempts, including the failed
  seed-0 job 3726169). X01 manifest: `manifests/X01_manifest.csv`.
- Environment: `scripts/env.sh`, per-job `environment.txt`, `docs/precision.md` (TE build), and the TE wheel
  in `wheels/`.
- Commands: X01 `sbatch scripts/x01_matrix.sbatch 800 "<seeds>" "8 16 32"`; other studies
  `sbatch scripts/cells_queue.sbatch configs/cells_phaseB.txt`; probe `sbatch scripts/ckpt_probe.sbatch`;
  X05 `sbatch scripts/x05_ddp.sbatch`.
- Figures: `scripts/x01_figures.py` (F1–F4), `scripts/x06_analysis.py` (F9), `scripts/x03_x04_analysis.py`
  (F6–F8), `scripts/x07_analysis.py`, `scripts/x05_ddp_analysis.py` (F5). All are CSV-only and regenerate from
  archived results.
- Evaluation: `pilot_runner.evaluate` (token-sum NLL over 128 fixed blocks). Profiler methodology: X02
  (`results/p2_midterm/proof-3497550/`).

## References

All links were checked and accessed on 2026-12-09. Documentation pages are versioned; the versions we ran
against are in the per-job `environment.txt` files.

- [R01] Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", arXiv:2106.09685. https://arxiv.org/abs/2106.09685
- [R04] NVIDIA Transformer Engine, "Using FP8 and FP4 with Transformer Engine". https://nvidia.github.io/TransformerEngine/examples/fp8_primer.html
- [R05] NVIDIA Transformer Engine PyTorch API, https://nvidia.github.io/TransformerEngine/api/pytorch.html ; low-precision
  training introduction, https://docs.nvidia.com/deeplearning/transformer-engine/features/low_precision_training/introduction/introduction.html
- [R06] Hugging Face PEFT LoRA guide, https://huggingface.co/docs/peft/main/en/conceptual_guides/lora ; API,
  https://huggingface.co/docs/peft/main/package_reference/lora
- [R07] Hugging Face PEFT quantization / Transformer Engine compatibility. https://huggingface.co/docs/peft/developer_guides/quantization
- [R08] PyTorch DistributedDataParallel. https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html
- [R09] PyTorch AMP. https://docs.pytorch.org/docs/stable/amp.html
- [R11] TorchAO float8 training. https://docs.pytorch.org/ao/stable/workflows/training.html
- [R12] Qwen/Qwen2.5-1.5B model card (revision 8faed761). https://huggingface.co/Qwen/Qwen2.5-1.5B
- [R13] Salesforce WikiText dataset card (revision b08601e0). https://huggingface.co/datasets/Salesforce/wikitext
- [R15] NCSA DeltaAI system architecture. https://docs.ncsa.illinois.edu/systems/deltaai/en/latest/user-guide/architecture.html
- [R16] Choi et al., "FALQON: Accelerating LoRA Fine-tuning with Low-Bit Floating-Point Arithmetic", NeurIPS 2025, arXiv:2510.24061. https://arxiv.org/abs/2510.24061
- [R17] Lee et al., "To FP8 and Back Again: Quantifying the Effects of Reducing Precision on LLM Training Stability", arXiv:2405.18710. https://arxiv.org/abs/2405.18710
- [R18] Merity et al., "Pointer Sentinel Mixture Models" (WikiText), arXiv:1609.07843. https://arxiv.org/abs/1609.07843
- [R20] Micikevicius et al., "FP8 Formats for Deep Learning", arXiv:2209.05433. https://arxiv.org/abs/2209.05433
- [R21] Peng et al., "FP8-LM: Training FP8 Large Language Models", arXiv:2310.18313. https://arxiv.org/abs/2310.18313
- [R22] Perez et al., "Training and inference of large language models using 8-bit floating point", arXiv:2309.17224. https://arxiv.org/abs/2309.17224
- [R23] Fishman et al., "Scaling FP8 training to trillion-token LLMs", arXiv:2409.12517. https://arxiv.org/abs/2409.12517
- [R24] Wang et al., "A Comprehensive FP8 Training Recipe for Reasoning-Enhanced Language Models" (InfiR2), arXiv:2509.22536. https://arxiv.org/abs/2509.22536
- [R25] Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs", arXiv:2305.14314. https://arxiv.org/abs/2305.14314
- [R26] Park et al., "Rethinking the Rank Threshold for LoRA Fine-Tuning", arXiv:2605.03724. https://arxiv.org/abs/2605.03724

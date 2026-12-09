# DipDesk: rank × precision in LoRA fine-tuning (code)

Everything here runs on NCSA DeltaAI GH200 nodes (linux-aarch64, sm_90). Do all GPU and model work in a Slurm
allocation, never on a login node.

## 1. Environment
```bash
source scripts/env.sh          # shared venv (needs delta_bcrc group access)
# without access, build your own in ~5 min from the prebuilt TE wheel:
bash scripts/install_env_from_wheel.sh ~/envs/dipdesk && export DIPDESK_VENV=~/envs/dipdesk
```
Stack: torch 2.10.0+cu129, transformers 4.57.6, peft 0.21.2, Transformer Engine 2.20.2, cuDNN 9.27
(`requirements.lock` holds the full pip freeze; `docs/precision.md` explains the TE build). The model and dataset
are read from `HF_HOME` in offline mode. The first run builds the tokenized cache in `DIPDESK_CACHE` and checks
the SHA-256 values in `manifests/protocol_v1.yaml` / `data/dataset_hashes.json`.

## 2. One small run (reproduction check)
```bash
sbatch scripts/repro_check.sbatch      # pytest + re-run two archived 200-update runs (bf16, fp8_te r16); PASS if every eval point within 0.002
```
One run by hand (inside an allocation):
```bash
python src/pilot_runner.py --mode fp8_te --rank 16 --seed 1 --updates 800 --max-train-tokens 20000000 \
  --eval-every 50 --out results/my_runs
```
`--mode` is one of fp32 | bf16 | fp16 | bf16_te | fp8_te (definitions: `manifests/protocol_v1.yaml`,
`src/precision.py`). Each run directory holds config.json, run.json, precision.json, coverage.json,
param_audit.json, train.csv and eval.csv.

## 3. Experiments
| study | command |
|---|---|
| X01 matrix | `sbatch scripts/x01_matrix.sbatch 800 "0 1 2 3" "8 16 32"` |
| X02 FP8 evidence | `sbatch scripts/p2_midterm.sbatch` (profiler), `scripts/layer_error_check.py` |
| X03/X04 checkpoints + probe | `sbatch scripts/cells_queue.sbatch configs/cells_phaseB_x04_ckpt.txt`; `sbatch scripts/x03x04_seed2.sbatch`; `SEEDS=1 sbatch scripts/ckpt_probe.sbatch` |
| X05 bench / DDP | `sbatch scripts/x05_bench.sbatch`; `sbatch scripts/x05_ddp.sbatch` |
| X06 full FT, X07 | `sbatch scripts/cells_queue.sbatch configs/cells_phaseB_x06.txt` / `..._x07.txt` |

## 4. Regenerate every figure from archived results (CSV only, no GPU)
```bash
PY=$DIPDESK_VENV/bin/python
$PY scripts/build_ledger.py            # manifests/ledger.csv, X01_manifest.csv, X01_interaction.*
$PY scripts/x01_figures.py             # F1-F4  -> results/figures
$PY scripts/x03_x04_analysis.py        # F6-F8  -> results/x03_summary, results/x04_summary
$PY scripts/x06_analysis.py            # F9     -> results/x06_summary
$PY scripts/x07_analysis.py            # X07    -> results/x07_summary
$PY scripts/x05_ddp_analysis.py results/x05_ddp/job-<id>   # F5
$PY scripts/build_release.py           # rebuild release/
```

## 5. The five precision policies (exact arithmetic)
Master weights, gradients of trainable parameters and AdamW state are FP32 in every mode. TF32 is off.
- **fp32**: every op in FP32.
- **bf16**: `torch.autocast(bfloat16)`: matmuls and other autocast-eligible ops run in BF16, reductions and the
  loss in FP32.
- **fp16**: `torch.autocast(float16)` + `GradScaler` (2^16, ×2 every 2000 steps, ×0.5 on overflow). Gradients are
  unscaled once after 4 microbatches, then clipped to 1.0.
- **bf16_te**: bf16 autocast, with the 196 decoder projections run by `te.Linear` (FP8 disabled). This is the
  backend control for fp8_te.
- **fp8_te**: bf16_te + `te.autocast(DelayedScaling(HYBRID, amax_history_len=16, max, margin=0))`. The 196 frozen
  decoder projection GEMMs run in FP8: inputs and weights E4M3 in forward, gradients E5M2 in backward,
  per-tensor scale = format max / max(amax over the last 16 iterations). LoRA A/B, attention, norms,
  embeddings, lm_head and the loss are not FP8.

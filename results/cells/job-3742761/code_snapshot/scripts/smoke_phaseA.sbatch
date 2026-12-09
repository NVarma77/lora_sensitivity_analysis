#!/bin/bash
# Phase A smoke test on a COMPUTE node (never on a login node: NCSA 30-min CPU cap).
# Checks the new runner features with tiny budgets before the real X03/X04/X05/X06/X07 jobs:
#   1) pytest  2) --save-at checkpoints  3) fp8_te + --fp8-amax-history-len + --fp8-log-every
#   4) --method full (full FT)  5) 2-GPU torchrun DDP
# Usage (repo root): sbatch scripts/smoke_phaseA.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --time=00:40:00
#SBATCH --job-name=p2-smokeA
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
OUT=results/smoke_phaseA/job-${SLURM_JOB_ID}
mkdir -p "$OUT"
COMMON=(--seed 1 --updates 4 --global-batch 4 --micro 1 --val-blocks 2 --max-train-tokens 20000000
        --eval-every 2 --warmup-frac 0.5)
status=0
step() { local name=$1; shift; echo "=== $name: $*"; if "$@" > "$OUT/$name.log" 2>&1; then echo "PASS $name";
         else echo "FAIL $name (see $OUT/$name.log)"; tail -20 "$OUT/$name.log"; status=1; fi; }

step pytest python -m pytest -q
step ckpt_bf16 env CUDA_VISIBLE_DEVICES=0 python -u src/pilot_runner.py --mode bf16_te --rank 8 "${COMMON[@]}" \
     --save-at 0,2,4 --out "$OUT" --run-id ckpt_bf16
ls -l "$OUT"/ckpt_bf16/ckpt 2>/dev/null
step fp8_amax env CUDA_VISIBLE_DEVICES=0 python -u src/pilot_runner.py --mode fp8_te --rank 16 "${COMMON[@]}" \
     --save-at 0,4 --fp8-amax-history-len 1 --fp8-log-every 1 --out "$OUT" --run-id fp8_amax1
step full_ft env CUDA_VISIBLE_DEVICES=0 python -u src/pilot_runner.py --mode bf16 --method full "${COMMON[@]}" \
     --out "$OUT" --run-id full_bf16
step ddp2 python -m torch.distributed.run --standalone --nproc_per_node=2 src/pilot_runner.py --mode bf16_te --rank 16 "${COMMON[@]}" \
     --out "$OUT" --run-id ddp2_bf16
echo "SMOKE $([ $status = 0 ] && echo ALL PASS || echo HAD FAILURES) -> $OUT"
exit $status

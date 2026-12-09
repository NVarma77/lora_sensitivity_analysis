#!/bin/bash
# X03/X04 fixed-checkpoint probe (scripts/ckpt_probe.py) on 1 GPU. Optional PREFLIGHT=1 also runs the X05 DDP
# preflight first (the interactive QOS allows one job per user, so both share this allocation).
# Usage (repo root):  SEEDS=1 PREFLIGHT=1 sbatch scripts/ckpt_probe.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=01:00:00
#SBATCH --job-name=p2-probe
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
SEEDS=${SEEDS:-1}
OUT=results/x03x04_probe/job-${SLURM_JOB_ID}
mkdir -p "$OUT/code_snapshot"
scripts/version_lock.sh "$OUT/environment.txt"
cp -r src scripts "$OUT/code_snapshot/"; git diff HEAD > "$OUT/code_snapshot/uncommitted.diff"
git rev-parse HEAD > "$OUT/code_snapshot/commit.txt"
if [ "${PREFLIGHT:-0}" = 1 ]; then echo "[job] X05 preflight"; bash scripts/x05_ddp_preflight.sbatch; fi
echo "[job] probe seeds=$SEEDS"
CUDA_VISIBLE_DEVICES=0 python -u "$OUT/code_snapshot/scripts/ckpt_probe.py" --seeds "$SEEDS" --out "$OUT" 2>&1 | tee "$OUT/probe.log"
echo DONE

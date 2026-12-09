#!/bin/bash
# Preflight for scripts/x05_ddp.sbatch: every mode at 1/2/4 GPUs for a few updates, same command line
# shape (snapshot runner, pinned OMP threads), then the analysis script over the output. Checks that FP8 and
# eager BF16 work under DDP at 4 GPUs and that G>1 reproduces the G=1 loss trajectory.
# Usage (repo root):  sbatch scripts/x05_ddp_preflight.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=00:45:00
#SBATCH --job-name=p3-x05pre
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
OUT=results/x05_ddp_preflight/job-${SLURM_JOB_ID}
mkdir -p "$OUT/logs" "$OUT/code_snapshot"
cp -r src scripts "$OUT/code_snapshot/"
export OMP_NUM_THREADS=16
RUNNER=$OUT/code_snapshot/src/pilot_runner.py
fail=0
for mode in bf16 bf16_te fp8_te; do for g in 1 2 4; do
  id=X05-r16-$mode-g$g-rep1
  python -m torch.distributed.run --standalone --nproc_per_node=$g "$RUNNER" --mode $mode --rank 16 --seed 1 \
    --updates 6 --global-batch 32 --micro 8 --eval-every 100000 --val-blocks 8 --max-train-tokens 20000000 \
    --out "$OUT" --run-id "$id" > "$OUT/logs/$id.log" 2>&1
  rc=$?; [ $rc -ne 0 ] && fail=1
  echo "[pre] $id exit $rc :: $(tail -1 "$OUT/logs/$id.log")"
done; done
python scripts/x05_ddp_analysis.py "$OUT" --warmup 1
[ $fail -eq 0 ] && echo "PREFLIGHT ALL PASS" || echo "PREFLIGHT FAILURES"

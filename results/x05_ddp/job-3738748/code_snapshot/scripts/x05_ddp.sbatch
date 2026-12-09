#!/bin/bash
# X05: 1/2/4-GPU DDP strong scaling, LoRA r16, fixed global batch 32 (micro 8, accum 4 split across ranks),
# same seed/data order at every GPU count. Runs one at a time on a whole node so timings don't interfere.
# 150 updates per run; analysis drops the first 30 as warmup. 3 repeats per config, interleaved
# (repeat-major) so slow drift in node state is spread across configs.
# Modes: bf16 (eager, the X01 BF16), bf16_te (backend-matched control) and fp8_te.
# Usage (repo root):  sbatch scripts/x05_ddp.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --exclusive
#SBATCH --time=02:30:00
#SBATCH --job-name=p3-x05ddp
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
OUT=results/x05_ddp/job-${SLURM_JOB_ID}
mkdir -p "$OUT/logs" "$OUT/code_snapshot"
scripts/version_lock.sh "$OUT/environment.txt"
cp -r src scripts "$OUT/code_snapshot/"; git diff HEAD > "$OUT/code_snapshot/uncommitted.diff"
git rev-parse HEAD > "$OUT/code_snapshot/commit.txt"
nvidia-smi topo -m > "$OUT/topology.txt" 2>&1
UPD=${UPDATES:-150}
# torch.distributed.run sets OMP_NUM_THREADS=1 only when nproc > 1; pin it so g1/g2/g4 match.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-16}
# Run the snapshot taken above, so edits to src/ during this job cannot leak into later runs.
RUNNER=$OUT/code_snapshot/src/pilot_runner.py
for rep in 1 2 3; do for mode in bf16 bf16_te fp8_te; do for g in 1 2 4; do
  id=X05-r16-$mode-g$g-rep$rep
  log=$OUT/logs/$id.log
  t0=$(date +%s)
  python -m torch.distributed.run --standalone --nproc_per_node=$g "$RUNNER" --mode $mode --rank 16 --seed 1 \
    --updates $UPD --global-batch 32 --micro 8 --eval-every 100000 --max-train-tokens 20000000 \
    --out "$OUT" --run-id "$id" > "$log" 2>&1
  echo "[x05] $id exit $? wall $(( $(date +%s) - t0 ))s :: $(tail -1 "$log")"
done; done; done
echo DONE

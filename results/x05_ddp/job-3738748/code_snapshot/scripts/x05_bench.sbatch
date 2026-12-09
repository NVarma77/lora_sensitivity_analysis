#!/bin/bash
# X05 isolated throughput/memory benchmark on one 4-GPU GH200 node. Cells = MODES x RANKS x REPS,
# one process per cell, one worker per GPU pulling from a shared queue (fp32 first, it is slowest).
# Each cell sweeps microbatch 8/16/32 at global batch 32 x 512 (scripts/x05_bench.py).
# Usage (repo root):  sbatch scripts/x05_bench.sbatch ["RANKS"] [REPS] ["MODES"]
#   or, inside an salloc:  srun --ntasks=1 bash scripts/x05_bench.sbatch "8 16 32" 2
# Output: results/x05/job-<id>/ (per-cell JSON, logs, x05_bench.md/.csv/.png).
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=00:45:00
#SBATCH --job-name=p3-x05
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
RANKS=(${1:-8 16 32})
REPS=${2:-2}
MODES=(${3:-fp32 fp8_te bf16_te bf16 fp16})
OUT=results/x05/job-${SLURM_JOB_ID}
mkdir -p "$OUT/logs" "$OUT/code_snapshot"
scripts/version_lock.sh "$OUT/environment.txt"
cp -r src scripts "$OUT/code_snapshot/" && git diff HEAD > "$OUT/code_snapshot/uncommitted.diff"
git rev-parse HEAD > "$OUT/code_snapshot/commit.txt"

QUEUE=$OUT/queue.txt
LOCK=$OUT/queue.lock
: > "$QUEUE"
for rep in $(seq 1 "$REPS"); do for mode in "${MODES[@]}"; do for r in "${RANKS[@]}"; do
  echo "$mode $r $rep" >> "$QUEUE"; done; done; done

worker() {  # GPU
  local gpu=$1 line mode r rep
  while true; do
    line=$(flock "$LOCK" bash -c 'l=$(head -1 "$0"); sed -i 1d "$0"; echo "$l"' "$QUEUE")
    [ -z "$line" ] && break
    read -r mode r rep <<< "$line"
    CUDA_VISIBLE_DEVICES=$gpu python scripts/x05_bench.py --mode "$mode" --rank "$r" --rep "$rep" --out "$OUT" \
      > "$OUT/logs/$mode-r$r-rep$rep-gpu$gpu.log" 2>&1
    echo "[gpu$gpu] $mode r$r rep$rep exit $?"
  done
}

for gpu in 0 1 2 3; do worker $gpu & sleep 5; done
wait
python scripts/x05_bench.py --summarize "$OUT" > "$OUT/summary.log" 2>&1
echo "[summary] exit $?"
echo DONE

#!/bin/bash
# Generic 4-GPU cell queue: each line of CELLS_FILE is "<out_dir> <pilot_runner args...>"; one worker per
# GPU pulls the next line. Lines starting with # are skipped. Runs pytest first (logged, does not block).
# Usage (repo root):  sbatch scripts/cells_queue.sbatch configs/cells_phaseB.txt
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=02:30:00
#SBATCH --job-name=p2-cells
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
CELLS=${1:?cells file}
JOBDIR=results/cells/job-${SLURM_JOB_ID}
mkdir -p "$JOBDIR/logs" "$JOBDIR/code_snapshot"
scripts/version_lock.sh "$JOBDIR/environment.txt"
cp -r src scripts "$JOBDIR/code_snapshot/"; cp "$CELLS" "$JOBDIR/"
git diff HEAD > "$JOBDIR/code_snapshot/uncommitted.diff"; git rev-parse HEAD > "$JOBDIR/code_snapshot/commit.txt"
python -m pytest -q > "$JOBDIR/pytest.txt" 2>&1; echo "[pytest] $(tail -1 "$JOBDIR/pytest.txt")"

QUEUE=$JOBDIR/queue.txt; LOCK=$JOBDIR/queue.lock
grep -v '^\s*#' "$CELLS" | grep -v '^\s*$' > "$QUEUE"
echo "[queue] $(wc -l < "$QUEUE") cells"
n=0
worker() {
  local gpu=$1 line out args log
  while true; do
    line=$(flock "$LOCK" bash -c 'l=$(head -1 "$0"); sed -i 1d "$0"; echo "$l"' "$QUEUE")
    [ -z "$line" ] && break
    out=${line%% *}; args=${line#* }
    mkdir -p "$out"
    log="$JOBDIR/logs/$(echo "$args" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-120).log"
    CUDA_VISIBLE_DEVICES=$gpu python -u src/pilot_runner.py $args --out "$out" > "$log" 2>&1
    echo "[gpu$gpu] exit $? :: $args :: $(tail -1 "$log")"
  done
}
for gpu in 0 1 2 3; do worker $gpu & sleep 5; done
wait
echo DONE

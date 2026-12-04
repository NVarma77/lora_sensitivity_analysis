#!/bin/bash
# X01 seed matrix on one 4-GPU GH200 node, through the P2 stand-in runner (ADR-001; these are
# stand-in cells until P1's trainer lands). Cells = MODES x RANKS for one SEED, pulled from a
# shared queue by one worker per GPU (slowest cells, fp32, first).
# Usage (repo root):  sbatch scripts/x01_matrix.sbatch UPDATES SEED "RANKS" ["MODES"]
#   e.g. sbatch scripts/x01_matrix.sbatch 800 1 "16 32"
# Builds the T20000000 dataset cache first if it is missing.
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=01:45:00
#SBATCH --job-name=p2-x01
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
source scripts/env.sh
UPDATES=${1:-800}
SEED=${2:-1}
RANKS=(${3:-16 32})
MODES=(${4:-fp32 fp8_te bf16_te bf16 fp16})
TRAIN_TOKENS=20000000
OUT=results/x01_seed${SEED}/job-${SLURM_JOB_ID}
mkdir -p "$OUT/logs"
scripts/version_lock.sh "$OUT/environment.txt"
mkdir -p "$OUT/code_snapshot" && cp -r src scripts "$OUT/code_snapshot/" && git diff HEAD > "$OUT/code_snapshot/uncommitted.diff"
git rev-parse HEAD > "$OUT/code_snapshot/commit.txt"
python -m pytest -q > "$OUT/pytest.txt" 2>&1; tail -1 "$OUT/pytest.txt"

python - <<EOF  # build the dataset cache once, before the parallel workers (they would race on it)
import sys; sys.path.insert(0, "src")
import pilot_runner as pr
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(pr.MODEL_ID, revision=pr.MODEL_REVISION)
print("[data]", pr.build_dataset(tok, 512, $TRAIN_TOKENS, 128)["key"])
EOF

QUEUE=$OUT/queue.txt
: > "$QUEUE"
for mode in "${MODES[@]}"; do for r in "${RANKS[@]}"; do echo "$mode $r" >> "$QUEUE"; done; done
LOCK=$OUT/queue.lock

worker() {  # GPU
  local gpu=$1 line mode r
  while true; do
    line=$(flock "$LOCK" bash -c 'l=$(head -1 "$0"); sed -i 1d "$0"; echo "$l"' "$QUEUE")
    [ -z "$line" ] && break
    read -r mode r <<< "$line"
    CUDA_VISIBLE_DEVICES=$gpu python src/pilot_runner.py --mode "$mode" --rank "$r" --seed "$SEED" \
      --updates "$UPDATES" --eval-every 50 --max-train-tokens $TRAIN_TOKENS --out "$OUT" \
      > "$OUT/logs/$mode-r$r.log" 2>&1
    echo "[gpu$gpu] $mode r$r exit $?: $(tail -1 "$OUT/logs/$mode-r$r.log")"
  done
}

for gpu in 0 1 2 3; do worker $gpu & sleep 5; done
wait
for r in "${RANKS[@]}"; do
  python scripts/plot_pilots.py "$OUT"/P2PILOT-*-r$r-* --out "$OUT/figures-r$r" \
    --title "Qwen2.5-1.5B + LoRA r=$r on WikiText-103: X01 stand-in, seed $SEED, $UPDATES updates (GH200)" > "$OUT/figures-r$r.log" 2>&1
  echo "[plots] r$r exit $?"
done
if [ "${PROBE:-1}" = 1 ]; then  # task 5: FP8 warmup probe (after the matrix, so it can't skew tokens/s)
  CUDA_VISIBLE_DEVICES=0 python scripts/fp8_warmup_probe.py --out "$OUT/fp8_warmup_probe" \
    > "$OUT/logs/fp8_warmup_probe.log" 2>&1
  echo "[probe] exit $?: $(tail -1 "$OUT/logs/fp8_warmup_probe.log")"
fi
echo DONE

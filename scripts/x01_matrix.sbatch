#!/bin/bash
# X01 seed matrix on one 4-GPU GH200 node, through the P2 stand-in runner (ADR-001; these are
# stand-in cells until P1's trainer lands). Cells = MODES x RANKS x SEEDS, pulled from one
# shared queue by one worker per GPU (slowest cells, fp32, first). Each seed writes to its own
# results/x01_seed<S>/job-<id>/.
# Usage (repo root):  sbatch scripts/x01_matrix.sbatch UPDATES "SEEDS" "RANKS" ["MODES"]
#   e.g. sbatch scripts/x01_matrix.sbatch 800 1 "16 32"
#   or, inside an salloc:  PROBE=0 srun --ntasks=1 bash scripts/x01_matrix.sbatch 800 "1 2 3" 8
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
SEEDS=(${2:-1})
RANKS=(${3:-16 32})
MODES=(${4:-fp32 fp8_te bf16_te bf16 fp16})
TRAIN_TOKENS=20000000
outdir() { echo "results/x01_seed$1/job-${SLURM_JOB_ID}"; }
for SEED in "${SEEDS[@]}"; do
  OUT=$(outdir "$SEED")
  mkdir -p "$OUT/logs"
  scripts/version_lock.sh "$OUT/environment.txt"
  mkdir -p "$OUT/code_snapshot" && cp -r src scripts "$OUT/code_snapshot/" && git diff HEAD > "$OUT/code_snapshot/uncommitted.diff"
  git rev-parse HEAD > "$OUT/code_snapshot/commit.txt"
done
OUT=$(outdir "${SEEDS[0]}")  # shared queue, pytest and probe live under the first seed's dir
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
for mode in "${MODES[@]}"; do for r in "${RANKS[@]}"; do for s in "${SEEDS[@]}"; do
  echo "$mode $r $s" >> "$QUEUE"; done; done; done
LOCK=$OUT/queue.lock

worker() {  # GPU
  local gpu=$1 line mode r s o
  while true; do
    line=$(flock "$LOCK" bash -c 'l=$(head -1 "$0"); sed -i 1d "$0"; echo "$l"' "$QUEUE")
    [ -z "$line" ] && break
    read -r mode r s <<< "$line"
    o=$(outdir "$s")
    CUDA_VISIBLE_DEVICES=$gpu python src/pilot_runner.py --mode "$mode" --rank "$r" --seed "$s" \
      --updates "$UPDATES" --eval-every 50 --max-train-tokens $TRAIN_TOKENS --out "$o" \
      > "$o/logs/$mode-r$r.log" 2>&1
    echo "[gpu$gpu] s$s $mode r$r exit $?: $(tail -1 "$o/logs/$mode-r$r.log")"
  done
}

for gpu in 0 1 2 3; do worker $gpu & sleep 5; done
wait
for s in "${SEEDS[@]}"; do for r in "${RANKS[@]}"; do
  o=$(outdir "$s")
  python scripts/plot_pilots.py "$o"/P2PILOT-*-r$r-* --out "$o/figures-r$r" \
    --title "Qwen2.5-1.5B + LoRA r=$r on WikiText-103: X01 stand-in, seed $s, $UPDATES updates (GH200)" > "$o/figures-r$r.log" 2>&1
  echo "[plots] s$s r$r exit $?"
done; done
if [ "${PROBE:-1}" = 1 ]; then  # task 5: FP8 warmup probe (after the matrix, so it can't skew tokens/s)
  CUDA_VISIBLE_DEVICES=0 python scripts/fp8_warmup_probe.py --out "$OUT/fp8_warmup_probe" \
    > "$OUT/logs/fp8_warmup_probe.log" 2>&1
  echo "[probe] exit $?: $(tail -1 "$OUT/logs/fp8_warmup_probe.log")"
fi
echo DONE

#!/bin/bash
# Reproduction check (handbook §22.4 sign-off): run from a CLEAN CHECKOUT. pytest, then re-run two archived
# 200-update runs with their exact command lines and compare every eval point (updates 0..200, every 25):
#   bf16   LoRA r16 = results/x06/X06LORA-...-r16-bf16-s1-...-3727458   (20M-token cache)
#   fp8_te LoRA r16 = results/p2_midterm/pilots-3497564/pilots/P2PILOT-...-r16-fp8_te-...   (8M-token cache, midterm X02 pilot)
# Pass = max |val loss difference| <= 0.002 for both (GPU kernels are not bitwise deterministic).
# Usage: git clone <repo> repro && cd repro && sbatch scripts/repro_check.sbatch [ARCHIVE_REPO_ROOT]
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --time=00:40:00
#SBATCH --job-name=repro
#SBATCH --output=repro-%j.out
set -uo pipefail
source scripts/env.sh
ARCH=${1:-/u/nvarma2/lora_sensitivity_analysis}
OUT=repro_out/job-${SLURM_JOB_ID}; mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"; git status --porcelain > "$OUT/git_status.txt"
python -m pytest -q > "$OUT/pytest.txt" 2>&1; echo "[pytest] $(tail -1 "$OUT/pytest.txt")"
CUDA_VISIBLE_DEVICES=0 python -u src/pilot_runner.py --mode bf16 --rank 16 --seed 1 --updates 200 --eval-every 25 \
  --max-train-tokens 20000000 --run-prefix X06LORA --out "$OUT" > "$OUT/bf16.log" 2>&1 &
sleep 60   # let the first process build its dataset cache entry before the second one starts
CUDA_VISIBLE_DEVICES=1 python -u src/pilot_runner.py --mode fp8_te --updates 200 --out "$OUT" > "$OUT/fp8_te.log" 2>&1 &
wait
python - "$OUT" "$ARCH" <<'PY'
import csv, glob, sys
out, arch = sys.argv[1], sys.argv[2]
refs = {"bf16": f"{arch}/results/x06/X06LORA-*-r16-bf16-s1-*-3727458/eval.csv",
        "fp8_te": f"{arch}/results/p2_midterm/pilots-3497564/pilots/*-r16-fp8_te-*/eval.csv"}
ok = True
for mode, refpat in refs.items():
    new, ref = glob.glob(f"{out}/*-r16-{mode}-s1-*/eval.csv"), glob.glob(refpat)
    if not new or not ref:
        print(f"{mode}: MISSING new={new} ref={ref}"); ok = False; continue
    v = {int(r["successful_update"]): float(r["val_loss"]) for r in csv.DictReader(open(new[0]))}
    w = {int(r["successful_update"]): float(r["val_loss"]) for r in csv.DictReader(open(ref[0]))}
    common = sorted(set(v) & set(w))
    dmax = max(abs(v[u] - w[u]) for u in common)
    print(f"{mode}: {len(common)} eval points, final new {v[common[-1]]:.5f} ref {w[common[-1]]:.5f}, max |diff| {dmax:.5f}")
    ok &= dmax <= 0.002 and len(common) == 9
print("REPRODUCTION", "PASS" if ok else "FAIL")
PY

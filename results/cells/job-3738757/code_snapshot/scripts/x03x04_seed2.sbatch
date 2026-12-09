#!/bin/bash
# Seed-2 checkpointed bf16_te/fp8_te runs (configs/cells_x03x04_seed2.txt), then the fixed-checkpoint probe on seed 2.
# Usage (repo root):  sbatch scripts/x03x04_seed2.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=01:45:00
#SBATCH --job-name=p2-x03s2
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
bash scripts/cells_queue.sbatch configs/cells_x03x04_seed2.txt
SEEDS=2 bash scripts/ckpt_probe.sbatch

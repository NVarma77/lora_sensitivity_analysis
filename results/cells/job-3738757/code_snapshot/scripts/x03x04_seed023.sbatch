#!/bin/bash
# Seeds 0, 2 and 3 checkpointed bf16_te/fp8_te runs (configs/cells_x03x04_seed023.txt), then the fixed-checkpoint probe on both.
# Usage (repo root):  sbatch scripts/x03x04_seed023.sbatch
#SBATCH --account=bcrc-dtai-gh
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --time=01:55:00
#SBATCH --job-name=p2-x03s023
#SBATCH --output=logs/%x-%j.out
set -uo pipefail
bash scripts/cells_queue.sbatch configs/cells_x03x04_seed023.txt
SEEDS=0,2,3 bash scripts/ckpt_probe.sbatch

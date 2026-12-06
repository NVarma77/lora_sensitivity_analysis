#!/bin/bash
#SBATCH --job-name=qwen_fp8_run
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --time=01:00:00

python dipdesk_p1_pilot.py --precision fp8 --rank 32


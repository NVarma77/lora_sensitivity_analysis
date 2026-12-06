# Archived from P1's push (commit 8380588), Dec 4 2026

Moved here instead of deleted. Nothing in the repo uses these files.

- `fp8_final.slurm`, `run_fp8.slurm`: do not run on this cluster. They pass `--precision fp8 --rank 32`,
  but `src/dipdesk_p1_pilot.py` takes `--precisions/--ranks` and exits on fp8. The script path is wrong
  from the repo root, `gh200` is not a partition here (use `ghx4`/`ghx4-interactive`), and neither
  script sets `--account`. FP8 cells come from `src/pilot_runner.py --mode fp8_te` (`scripts/x01_matrix.sbatch`).
- `trainer_state_r{8,16,32}.json`: HF-Trainer states (batch 2, 200 steps) from the earlier HF-Trainer
  notebook, not from `dipdesk_p1_pilot.py`.

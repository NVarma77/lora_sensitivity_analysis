Draft message to the team (edit before sending)

---

Hi all, Person 2 update, Dec 3.

**Results: X01 precision matrix, 3 seeds**
- 5 modes x ranks 16/32 x seeds 1-3, 800 updates each: 30 runs, all completed, 0 skipped steps.
- FP8 (TE) costs **+0.0097 ± 0.0002 nats (r16) / +0.0093 ± 0.0003 (r32)** of val loss vs FP32. This is
  about 40x the seed spread, so the gap is real. BF16 costs +0.0005. FP16 matches FP32.
- Table and figure: `results/x01_summary/`. Write-up: `docs/p2_x01_seed1.md` (sections 3-4).

**Thanks, [P1], for the pilot.** I compared it with my results: it reproduces the FP32/BF16/FP16 ordering
on separate code and hardware (BF16 about +0.001, FP16 = FP32 at r8/16/32). That gives us an independent check.
A few things I noticed:
- `scripts/fp8_final.slurm` / `run_fp8.slurm` won't run. They pass `--precision fp8 --rank 32`, but the
  script takes `--precisions/--ranks`, it rejects fp8 by design, and `gh200` isn't a partition here.
  FP8 runs already exist through `src/pilot_runner.py --mode fp8_te`, so we can drop these scripts.
- `*.png.png` / `summary.csv.csv` have doubled extensions. Should we rename them?
- `results/trainer_state_*.json` look like they come from the old HF-Trainer notebook. Keep them or remove them?

**Rank 8:** your pilot included r=8, so I queued the r8 cells (all 5 modes incl. FP8, seeds 1-3,
about 2 h). The final matrix will be ranks 8/16/32.

**Decision still needed (ADR-002):** both trainers use the same recipe, and only `pilot_runner.py` has FP8.
I propose using it for the official X01 numbers and citing the P1 pilot as a replication. Any objections by [DATE]?

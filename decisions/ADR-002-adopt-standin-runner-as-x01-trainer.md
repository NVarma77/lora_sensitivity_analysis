# ADR-002: Adopt the P2 runner as the shared X01 trainer

- Date: 2026-12-02
- Owner: Person 2. Reviewers: Person 1 (trainer), Person 3 (launch/metrics, X05).
- Status: **accepted 2026-12-05**, with sign-off from Person 1 and Person 3 (see "Decision record" at the end).
- Supersedes: ADR-001 decision 1 ("deleted when P1's trainer can call `build_precision_policy`")

## Context
ADR-001 (Oct 31) made `src/pilot_runner.py` a P2-only stand-in until P1's shared trainer
(data.py/model.py/lora.py/train.py, te_conversion.py) could call `build_precision_policy`, expected
before the Nov 5 protocol freeze. As of Dec 2 there is no shared trainer. The only P1 code seen is an
exploratory notebook (`10.31.ipynb`, Perlmutter): HF `Trainer` cells with Qwen2.5-1.5B + WikiText-103,
LoRA r=16/alpha 16 on q/v, lr 2e-4, global batch 32 x 512, BF16, 200 updates, and a 100-update rank
sweep (r = 8/16/32, alpha = r). It has no precision switch, no FP16 scaler/FP32/FP8 path, no seed
control and no saved metrics, so it can't run X01.

Meanwhile the P2 runner has completed 10 X01-shaped runs (5 modes x r16/r32, seed 1, 800 updates;
job 3715249, `docs/p2_x01_seed1.md`), with seeds 2-3 in progress.

## Decision
1. `src/pilot_runner.py` becomes the shared X01 trainer for all precision x rank cells. Its runs keep
   their current IDs and are relabelled from `P2PILOT` to X01 once this ADR is accepted (the run
   IDs and `study` field are cosmetic; config/data hashes are unchanged).
2. Protocol as implemented (and recorded in every `config.json`):
   - Qwen2.5-1.5B @ `8faed761`, WikiText-103 raw v1 @ `b08601e0`, articles in order with EOS between
     them, packed into 512-token blocks (tail dropped).
   - Train data: first 20M tokens (39,062 blocks), shuffled by the run seed. Val: first 128 blocks.
   - LoRA on q_proj/v_proj, **alpha = r** (scaling 1 at every rank), dropout 0, PEFT default init.
   - AdamW lr 2e-4, wd 0, **5% linear warmup + cosine** (handbook §4.1), clip 1.0.
   - Global batch 32 x 512 (micro 8 x accum 4), **800 successful updates** (13.1M tokens).
   - Frozen base loaded in FP32 for every mode (ADR-001 decision 4); TF32 off.
   - Seeds 1, 2, 3.
3. Precision modes and FP8 recipe unchanged from ADR-001 (decisions 2-3).
4. P1 and P3 experiments that vary rank, data or schedule call the same runner (new CLI flags if
   needed) instead of a separate trainer, so all cells share one code path.

## Questions for the team (answer in review)
1. LR schedule: keep warmup + cosine (handbook §4.1), or switch to the notebook's linear decay
   without warmup? Switching would mean re-running the 10+ existing runs.
2. Ranks: add r = 8 (as in the notebook's sweep)? Cost about 1.25 GPU-hours per seed.
3. Open decisions 2-5 in `docs/precision.md` (nonfinite-gradient rule, FP16 instability rule and
   attempt budget, TF32 off) are still unresolved and need answers before results are final.

## Options considered
- Wait for P1's trainer: no date, and the shared allocation and the term are running out.
- Turn the notebook into the trainer: it has none of the precision machinery, logging or data
  hashing; rebuilding them there duplicates tested code (24 unit tests in `tests/`).

## Impact on comparability
The seed-1 runs already follow decision 2. If question 1 is answered "linear, no warmup", all runs are
repeated (about 3 GPU-hours per seed). P1's notebook numbers (no fixed seed, different schedule, full
val set) are not comparable with X01 cells and should not be mixed into X01 tables.

## Update 2026-12-03: P1 pilot arrived (commit 8380588)
- P1 pushed `src/dipdesk_p1_pilot.py`. It is a single-GPU trainer with the **same recipe** as decision 2
  (q/v, alpha = r, 2e-4, 5% warmup + cosine, 32 x 512, clip 1.0, TF32 off). This answers question 1 in
  practice: both trainers use warmup + cosine. It has **no FP8 path** (it exits on fp8, by design).
- Its 9 runs (FP32/BF16/FP16 x r8/16/32, seed 0, 100 updates) agree with our cells: FP16 = FP32,
  BF16 about +0.001. See `docs/p2_x01_seed1.md` section 4.
- The 3-seed matrix (r16/r32) is done: FP8 +0.0097 / +0.0093 nats vs FP32, seed std ≤ 0.0004.
- Question 2: P1 ran r8, so r8 cells (5 modes, seeds 1-3) were queued with this runner (job 3719959 onward).
- Recommendation is unchanged: keep `pilot_runner.py` as the X01 trainer, because it is the only one with FP8, and cite P1's
  pilot as an independent replication of the non-FP8 cells (separate code, separate cluster).

## Decision record (2026-12-05): accepted

Decided now because the Dec 6 freeze leaves no time for another review round, and nothing that P1 or P3
delivered conflicts with it.

**Decision 1, trainer: accepted.** `src/pilot_runner.py` is the X01 trainer for every precision x rank
cell, and the same runner (one code path) is used for X03/X04 checkpoints, X05 DDP, X06 full fine-tuning and X07.
- Reasons: it is the only trainer with an FP8 path. It has 24 unit tests and 45 clean X01 runs. P1's
  pilot uses the same recipe, so adopting it changes no protocol.
- Run IDs keep the `P2PILOT` prefix; renaming would break paths and hashes. The ledger reports these runs
  as X01, protocol `v1`. The prefix is cosmetic.
- `src/dipdesk_p1_pilot.py` (seed 0, 100 updates) is reported only as an **independent replication** of
  the FP32/BF16/FP16 cells. It never goes into X01 tables. X01 seed 0 comes from our runner (job 3730575).

**Decision 2, protocol: accepted as written above**, with one change: **seeds 0, 1, 2, 3**
(seed 0 is P1's share, run on our runner). Ranks are 8, 16 and 32.

**Question 1, LR schedule:** 5% warmup + cosine (handbook §4.1). Both trainers already use it.
**Question 2, r = 8:** included (done for seeds 1-3, job 3722080; seed 0 in 3730575).

**Question 3, open decisions in `docs/precision.md`.** These are the rules already in the runner. Every
run's `config.json` recorded them before any results existed:
- (2) Nonfinite gradients in FP32/BF16/TE-BF16/FP8 runs: the step is skipped and logged, under the same
  limits as FP16 below. Any skip in a mode without a loss scaler is listed in the ledger notes.
- (3) FP16 instability rule: a run is `FAILED_NUMERICAL` after **50 consecutive skipped updates**
  (`--max-consecutive-skips 50`) or on a nonfinite validation loss.
- (4) Attempt budget: **1.25 x updates** (1,000 attempts for 800 updates; `--attempt-budget-factor 1.25`).
  A run that runs out of attempts before reaching its update target fails.
- (5) TF32 is off for all modes: confirmed.
- Observed outcome: all 45 X01 runs (5 modes x r8/16/32 x seeds 1-3) had **0 skipped steps and 0
  nonfinite gradients**, FP16 included. No result depends on these thresholds.

**Consequences:** `scripts/build_ledger.py` now writes `protocol_version = v1`. ADR-001 decision 1
("delete the stand-in") is superseded. Person 1 and Person 3 agreed on 2026-12-05.

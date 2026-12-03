Draft message to the team (edit before sending)

---

Hi all, a status update from Person 2 and a proposal that needs a quick decision.

**Done**
- Seed 1 of the X01 precision matrix: 5 modes (FP32, BF16, FP16, TE BF16, TE FP8) x ranks 16/32,
  800 updates, all 10 runs completed with no skipped steps. FP16 matches FP32; BF16 is +0.0005 nats;
  FP8 is about +0.01 nats on val loss and slower than BF16 at this model size. Write-up:
  `docs/p2_x01_seed1.md`.
- FP8 stability probe: the very first FP8 step (before delayed scaling has history) has a mostly
  wrong LoRA gradient (cosine 0.27 vs BF16); after one pass it's ~0.97 and stays there.
- Seeds 2 and 3 are running now (~45 min each).

**Proposal (ADR-002, `decisions/ADR-002-adopt-standin-runner-as-x01-trainer.md`)**
We still don't have a shared trainer, and the Nov 5 freeze has passed. I propose we use my runner
(`src/pilot_runner.py`) as the X01 trainer for everyone. It already has all precision modes, logging,
data hashing and tests, and it matches the 10.31 notebook's setup (Qwen2.5-1.5B, WikiText-103,
q/v LoRA with alpha = r, lr 2e-4, batch 32 x 512).

Please reply by [DATE] on:
1. OK to adopt the runner as the shared trainer?
2. LR schedule: keep 5% warmup + cosine (handbook §4.1), or linear without warmup like the notebook?
3. Add rank 8 to the matrix?

[P1]: if you have a trainer beyond the notebook, send it over and I'll compare. Otherwise I'll
assume we go with ADR-002.

GPU budget: the project has ~1,430 of 3,000 hours left; the full 3-seed precision matrix costs
under 15.

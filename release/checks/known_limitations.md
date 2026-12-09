# Known limitations

(Copied from the report §6 by scripts/build_release.py.)


- One model (Qwen2.5-1.5B), one corpus (WikiText-103, with possible pretraining overlap), one task type
  (causal LM). No instruction tuning, and no generalization claim beyond this.
- 4 seeds for X01 and for the checkpoint probes (one fixed 8×512 batch per checkpoint). Single seed for X06.
  Two seeds for X07.
- 800 updates for X01 and 200 for X06. A longer budget could change the size of the gaps.
- FP8 covers only the frozen decoder GEMMs (196 te.Linear). LoRA adapter GEMMs, attention and lm_head are not
  FP8. Only delayed scaling was tested (no current/block scaling, no TorchAO [R11]).
- TE BF16 vs eager BF16 differ by backend. We show their loss is equal, but kernel-level differences still exist.
- Throughput depends on microbatch and GH200 specifics. X01 timing ran 4 jobs per node, so isolated timings
  come from the X05 bench.
- TE internal state is partly unobservable: amax_latest is zeroed on roll, and the timing of scale updates
  within an iteration is inferred, not read. The probe therefore reports range use at the scale both before and
  after the probe pass.
- Full FT LR was not tuned. FP8 full FT was not run.

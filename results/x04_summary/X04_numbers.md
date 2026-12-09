# X04 numbers (generated)

FP16 runs: 15; attempted steps 12000; skipped 0; nonfinite-grad steps 0; loss-scale values seen [65536.0]; scale changes 0.
Max unscaled grad L2 norm 0.210; max scaled norm 13780 (FP16 max 65504; bound on any element).

FP8 telemetry rows: 23625 (13542 cast tensors). scale x amax_history_max / format max: = 1 in 13067, < 1 in 475 (min 0.341; scale still set from a larger amax that has since left the window, i.e. conservative), > 1 in 0 (would mean the logged window holds a value above the representable range at the scale in use).

FP8 range input: max frac saturated (before/after scale) 2.65e-05/2.65e-05; median top-binade 7.72e-05; median underflow 4.46e-04; max underflow 1.23e-02
FP8 range weight: max frac saturated (before/after scale) 2.54e-06/2.54e-06; median top-binade 2.12e-05; median underflow 5.98e-05; max underflow 1.77e-04
FP8 range grad_output: max frac saturated (before/after scale) 3.18e-07/1.59e-07; median top-binade 0.00e+00; median underflow 9.54e-07; max underflow 1.95e-03
Isolated FP8 GEMM rel err u0: median 0.0293, max 0.0495 (layers.16.self_attn.o_proj)
Isolated FP8 GEMM rel err u100: median 0.0295, max 0.0494 (layers.16.self_attn.o_proj)
Isolated FP8 GEMM rel err u400: median 0.0295, max 0.0496 (layers.16.self_attn.o_proj)
Isolated FP8 GEMM rel err u800: median 0.0295, max 0.0496 (layers.16.self_attn.o_proj)
LoRA grad nonfinite fraction max: fp8 0.00e+00, bf16 0.00e+00
zero-grad fraction u0 fp8_te lora_A: median 1.000
zero-grad fraction u0 fp8_te lora_B: median 0.000
zero-grad fraction u0 bf16_te lora_A: median 1.000
zero-grad fraction u0 bf16_te lora_B: median 0.000
zero-grad fraction u100 fp8_te lora_A: median 0.000
zero-grad fraction u100 fp8_te lora_B: median 0.000
zero-grad fraction u100 bf16_te lora_A: median 0.000
zero-grad fraction u100 bf16_te lora_B: median 0.000


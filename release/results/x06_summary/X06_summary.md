# X06 summary (generated)

Val loss at update 0 (all arms, same pretrained model): 2.3997

| arm | val loss @200 | Δ vs FP32 same method | peak alloc GiB | static est. GiB | tok/s |
|---|---|---|---|---|---|
| full_ft fp32 | 2.1365 | +0.0000 | 52.2 | 23.0 | 4381 |
| full_ft bf16 | 2.1378 | +0.0013 | 46.33 | 23.0 | 24725 |
| lora_r16 fp32 | 2.1913 | +0.0000 | 29.11 | 5.78 | 6179 |
| lora_r16 bf16 | 2.1920 | +0.0007 | 24.83 | 5.78 | 32625 |
- full_ft q_proj: median ||ΔW||/||W0|| fp32 3.30e-03, bf16/fp32 ratio median 1.044 (range 1.023-1.074)
- full_ft v_proj: median ||ΔW||/||W0|| fp32 3.58e-03, bf16/fp32 ratio median 1.057 (range 1.038-1.077)
- lora_r16 q_proj: median ||ΔW||/||W0|| fp32 1.22e-02, bf16/fp32 ratio median 1.000 (range 0.983-1.009)
- lora_r16 v_proj: median ||ΔW||/||W0|| fp32 2.02e-02, bf16/fp32 ratio median 0.999 (range 0.989-1.006)
- q_proj: LoRA/full-FT relative update ratio (fp32) median 3.78 (range 1.96-5.55)
- v_proj: LoRA/full-FT relative update ratio (fp32) median 5.56 (range 4.30-12.00)

"""FP8 early-update stability probe (P2 task 5, stability analysis lead from X02).

Question: how wrong is the FP8 LoRA gradient on the first training passes, before delayed
scaling has amax history, and how quickly does it converge to the TE BF16 control?

Setup (fixed model state, no optimizer steps): Qwen2.5-1.5B converted to te.Linear, LoRA
(r, q_proj/v_proj) with lora_B set to small fixed random values so all LoRA grads are nonzero.
Reference = TE BF16 (bf16_te) gradient on a fixed probe microbatch (val blocks 0..7).
For each amax_history_len H, a FRESH FP8 model state is built, then FP8 forward+backward
"warmup" passes run on train microbatches (training-like: they fill both the forward
E4M3 and the backward E5M2 amax histories). After k total FP8 passes (k in CHECKPOINTS) the
probe batch is measured. Each probe is itself an FP8 pass and is counted in k.

Writes fp8_warmup_probe.csv and fp8_warmup_probe.md to --out.
"""

import argparse
import csv
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp8_backend  # noqa: E402
import pilot_runner as pr  # noqa: E402
from layer_error_check import errs, forward_arm  # noqa: E402
from precision import build_precision_policy  # noqa: E402

MICRO = 8
CHECKPOINTS = (0, 1, 2, 3, 4, 8, 16, 32)


def set_lora(model, lora):
    sd = dict(model.named_parameters())
    with torch.no_grad():
        for n, v in lora.items():
            sd[n].copy_(v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--histories", default="1,16,1024")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pr.MODEL_ID, revision=pr.MODEL_REVISION)
    data = pr.build_dataset(tok, 512, 8_000_000, 128)
    val, train = data["val"], data["train"]
    probe = val[:MICRO].to(dev)

    ref_model, _ = pr.build_model("bf16_te", args.rank, ["q_proj", "v_proj"], seed=1, device=dev)
    g = torch.Generator(device="cpu").manual_seed(123)
    lora = {}
    for n, p in ref_model.named_parameters():
        if "lora_B" in n:
            lora[n] = (torch.randn(p.shape, generator=g) * 1e-3).to(dev)
        elif "lora_A" in n:
            lora[n] = p.detach().clone()
    set_lora(ref_model, lora)
    ref = forward_arm(ref_model, build_precision_policy("bf16_te"), probe, [])
    ref_grad = torch.cat([ref["grads"][n].flatten() for n in sorted(ref["grads"])])
    ref_loss = float(ref["nll"].mean())
    del ref_model
    torch.cuda.empty_cache()

    rows = []
    for H in [int(h) for h in args.histories.split(",")]:
        model, _ = pr.build_model("bf16_te", args.rank, ["q_proj", "v_proj"], seed=1, device=dev)
        set_lora(model, lora)
        pol = build_precision_policy("fp8_te", fp8_recipe=fp8_backend.FP8RecipeConfig(amax_history_len=H))
        passes, nxt = 0, 0
        for k in CHECKPOINTS:
            while passes < k:  # training-like warmup: forward + backward on other val batches
                ids = train[MICRO * nxt: MICRO * (nxt + 1)].to(dev)
                nxt += 1
                forward_arm(model, pol, ids, [])
                passes += 1
            r = forward_arm(model, pol, probe, [])
            passes += 1
            grad = torch.cat([r["grads"][n].flatten() for n in sorted(r["grads"])])
            e = errs(grad, ref_grad)
            lg = errs(r["logits"], ref["logits"])
            rows.append({"amax_history_len": H, "prior_fp8_passes": k, "lora_grad_cosine": e["cosine"],
                         "lora_grad_rel_l2": e["rel_l2"], "logits_rel_l2": lg["rel_l2"],
                         "loss_fp8": float(r["nll"].mean()), "loss_bf16_te": ref_loss,
                         "loss_delta": float(r["nll"].mean()) - ref_loss})
            print(rows[-1], flush=True)
        del model
        torch.cuda.empty_cache()

    with open(out / "fp8_warmup_probe.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    md = ["# FP8 warmup probe: FP8 vs TE BF16 on a fixed batch, by prior FP8 passes", "",
          f"Qwen2.5-1.5B + LoRA r={args.rank} q/v, fixed LoRA (lora_B ~ 1e-3 N(0,1)), probe = val blocks 0-7. "
          "Prior passes are FP8 forward+backward on train batches (fills E4M3 and E5M2 histories). "
          "No optimizer steps.", "",
          "| amax_history_len | prior FP8 passes | LoRA grad cosine | LoRA grad rel L2 | logits rel L2 | loss delta (nats) |",
          "|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['amax_history_len']} | {r['prior_fp8_passes']} | {r['lora_grad_cosine']:.4f} | "
                  f"{r['lora_grad_rel_l2']:.4f} | {r['logits_rel_l2']:.4f} | {r['loss_delta']:+.4f} |")
    (out / "fp8_warmup_probe.md").write_text("\n".join(md) + "\n")
    print("DONE")


if __name__ == "__main__":
    main()

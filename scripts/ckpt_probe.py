"""X03 + X04 fixed-checkpoint numerical probe (handbook X03 procedure 1-4, X04 procedure 1-4).

For every saved LoRA checkpoint (results/x04_ckpt/*/ckpt/u{0,100,400,800}.pt) the same parameter values are
evaluated under TE BF16 (B) and TE FP8 (C) on one fixed probe minibatch (val blocks 0-7, 8 x 512 tokens).
No optimizer step is taken. The checkpoint's own training precision only selects the parameter values.

FP8 state: before each checkpoint's probe, WARMUP FP8 forward+backward passes on a fixed set of train
microbatches refill the delayed-scaling amax history (len 16), so no probe sees a cold or a previous
checkpoint's history. Warmup batches are the same for every checkpoint.

Preregistered layer rule (written before any probe ran): layers 0 / 14 / 27 (first, middle, last of 28),
attention q_proj and v_proj (the LoRA targets) for the weight-space measurements (X03); FP8 range/saturation
on layers 0/7/14/21/27 q_proj, v_proj, down_proj (same set as the runner's fp8_scaling.csv); isolated FP8 GEMM
error on every te.Linear (X04 error-by-layer).

Weight-space update (X03 c/d): for an adapter with deltaW = s B A (s = alpha/r), the first-order change of
deltaW under an SGD step of size eta on the LoRA params is  -eta * s (gB A + B gA).  We report G_W = s (gB A + B gA)
for B and C arms on the same checkpoint (cosine, relative error, norms) and normalise the precision error by
||deltaW|| and ||W0||. At u0, B = 0, so gA = 0 by construction and G_W = s gB A (first-step case).
AdamW's actual step is not linear in g; the optional cloned-optimizer step (X03 step 5) is not run because
optimizer state was not checkpointed. Both are stated as limitations.

Outputs (in --out): X03_gradient_alignment.csv, X03_network.csv, X04_grad_dist.csv, X04_fp8_range.csv,
X04_error_by_layer.csv, probe_meta.json.
"""

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp8_backend  # noqa: E402
import pilot_runner as pr  # noqa: E402
from layer_error_check import errs, forward_arm  # noqa: E402
from precision import build_precision_policy  # noqa: E402

MICRO = 8
WARMUP = 16
X03_LAYERS = re.compile(r"layers\.(0|14|27)\.self_attn\.(q_proj|v_proj)$")
RANGE_LAYERS = re.compile(r"layers\.(0|7|14|21|27)\.(self_attn\.(q_proj|v_proj)|mlp\.down_proj)$")
E4M3_MAX, E4M3_MIN_SUB = 448.0, 2.0 ** -9
E5M2_MAX, E5M2_MIN_SUB = 57344.0, 2.0 ** -16
RUN_RE = re.compile(r"X04CKPT-qwen15b-wt103-r(\d+)-(\w+?)-s(\d+)-g1-(\d+)$")


def short(name):
    m = pr._PROJ.search(name.replace(".base_layer", ""))
    return f"layers.{m.group(1)}.{m.group(2)}.{m.group(3)}" if m else name


def set_trainable(model, state, dev):
    sd = dict(model.named_parameters())
    missing = [n for n in state if n not in sd]
    if missing:
        raise KeyError(f"checkpoint keys not in model: {missing[:3]}")
    with torch.no_grad():
        for n, v in state.items():
            sd[n].copy_(v.to(dev))


def te_linears(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, fp8_backend.te.Linear)]


def scales(m):
    out = {}
    meta = getattr(m, "fp8_meta", None) or {}
    for key, roles in (("scaling_fwd", pr.FP8_FWD_ROLE), ("scaling_bwd", pr.FP8_BWD_ROLE)):
        st = meta.get(key)
        sc = getattr(st, "scale", None)
        if sc is None:
            continue
        sc = sc.detach().float().cpu()
        for j in range(sc.numel()):
            out[roles.get(j, str(j))] = float(sc[j])
    return out


def range_stats(x, scale, fmax, fmin):
    a = x.detach().float().abs().flatten()
    nz = a > 0
    y = a * scale
    n = a.numel()
    return {"amax_obs": float(a.max()), "frac_saturated": float((y >= fmax).sum()) / n,
            "frac_top_binade": float((y >= fmax / 2).sum()) / n,
            "frac_underflow": float(((y < fmin) & nz).sum()) / n, "frac_zero": float((~nz).sum()) / n}


def tensor_dist(g):
    g = g.detach().float().flatten()
    fin = torch.isfinite(g)
    a = g[fin].abs()
    q = torch.quantile(a[torch.randperm(a.numel(), device=a.device)[:1_000_000]] if a.numel() > 1_000_000 else a,
                       torch.tensor([0.5, 0.99], device=a.device)) if a.numel() else torch.tensor([float("nan")] * 2)
    return {"numel": g.numel(), "frac_zero": float((g == 0).sum()) / g.numel(),
            "frac_nonfinite": float((~fin).sum()) / g.numel(), "abs_p50": float(q[0]), "abs_p99": float(q[1]),
            "abs_max": float(a.max()) if a.numel() else float("nan"), "l2": float(a.norm())}


class Writer:
    def __init__(self, path):
        self.path, self.f, self.w = path, None, None

    def rows(self, rows):
        if not rows:
            return
        if self.w is None:
            self.f = open(self.path, "w", newline="")
            self.w = csv.DictWriter(self.f, list(rows[0]))
            self.w.writeheader()
        self.w.writerows(rows)
        self.f.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-root", default="results/x04_ckpt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--sources", default="bf16_te,fp8_te,fp16", help="training precisions whose checkpoints to probe")
    ap.add_argument("--ranks", default="8,16,32")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    seeds = {int(s) for s in args.seeds.split(",")}
    sources = set(args.sources.split(","))
    ranks = [int(r) for r in args.ranks.split(",")]

    runs = []
    for d in sorted(Path(args.ckpt_root).iterdir()):
        m = RUN_RE.match(d.name)
        if m and (d / "ckpt").is_dir() and int(m.group(3)) in seeds and m.group(2) in sources:
            runs.append({"dir": d, "rank": int(m.group(1)), "source": m.group(2), "seed": int(m.group(3))})
    print(f"[probe] {len(runs)} runs: {[r['dir'].name for r in runs]}", flush=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(pr.MODEL_ID, revision=pr.MODEL_REVISION)
    data = pr.build_dataset(tok, 512, 20_000_000, 128)
    probe = data["val"][:MICRO].to(dev)
    warm = [data["train"][MICRO * k: MICRO * (k + 1)].to(dev) for k in range(WARMUP)]
    pol_b = build_precision_policy("bf16_te")
    pol_c = build_precision_policy("fp8_te", fp8_recipe=fp8_backend.FP8RecipeConfig())

    W = {k: Writer(out / f"{k}.csv") for k in
         ("X03_gradient_alignment", "X03_network", "X04_grad_dist", "X04_fp8_range", "X04_error_by_layer")}
    meta = {"probe_batch": "val blocks 0-7 (8 x 512)", "warmup_fp8_passes": WARMUP,
            "warmup_batches": f"train blocks 0-{MICRO * WARMUP - 1}", "recipe": "delayed_scaling HYBRID len16 max",
            "x03_layers": X03_LAYERS.pattern, "range_layers": RANGE_LAYERS.pattern, "runs": [], "errors": []}

    for rank in ranks:
        rruns = [r for r in runs if r["rank"] == rank]
        if not rruns:
            continue
        model, _ = pr.build_model("bf16_te", rank, ["q_proj", "v_proj"], seed=1, device=dev)
        lins = te_linears(model)
        x03_mods = {short(n): m for n, m in model.named_modules()
                    if hasattr(m, "lora_A") and X03_LAYERS.search(short(n))}
        for run in rruns:
            for ck in sorted((run["dir"] / "ckpt").glob("u*.pt"), key=lambda p: int(p.stem[1:])):
                u = int(ck.stem[1:])
                key = {"seed": run["seed"], "rank": rank, "train_mode": run["source"], "update": u}
                t0 = time.time()
                try:
                    set_trainable(model, torch.load(ck, map_location="cpu"), dev)
                    # --- arm B: TE BF16, capture every te.Linear input for the isolated GEMM test
                    caps = {}
                    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: caps.__setitem__(n, i[0].detach()))
                             for n, m in lins]
                    rb = forward_arm(model, pol_b, probe, [])
                    for h in hooks:
                        h.remove()
                    # --- FP8 warmup (fills amax history with this checkpoint's statistics)
                    for ids in warm:
                        forward_arm(model, pol_c, ids, [])
                    # --- arm C: TE FP8, capture inputs + grad_outputs of range layers, scale before/after
                    sc_before = {n: scales(m) for n, m in lins if RANGE_LAYERS.search(short(n))}
                    rc_caps, rc_gout = {}, {}

                    def fwd_hook(mod, i, o, n):
                        rc_caps[n] = i[0].detach()
                        if o.requires_grad:
                            o.register_hook(lambda g, n=n: rc_gout.__setitem__(n, g.detach()))

                    hooks = [m.register_forward_hook(lambda mod, i, o, n=n: fwd_hook(mod, i, o, n))
                             for n, m in lins if RANGE_LAYERS.search(short(n))]
                    rc = forward_arm(model, pol_c, probe, [])
                    for h in hooks:
                        h.remove()
                    sc_after = {n: scales(m) for n, m in lins if RANGE_LAYERS.search(short(n))}

                    # --- X03 network-level + all-LoRA gradient comparison
                    names = sorted(rb["grads"])
                    gb = torch.cat([rb["grads"][n].flatten() for n in names])
                    gc = torch.cat([rc["grads"][n].flatten() for n in names])
                    eg, el = errs(gc, gb), errs(rc["logits"], rb["logits"])
                    dn = (rc["nll"] - rb["nll"]).abs()
                    W["X03_network"].rows([{**key, "loss_bf16_te": float(rb["nll"].mean()),
                                            "loss_fp8_te": float(rc["nll"].mean()),
                                            "loss_delta": float(rc["nll"].mean() - rb["nll"].mean()),
                                            "token_nll_absdelta_mean": float(dn.mean()),
                                            "token_nll_absdelta_p99": float(torch.quantile(dn.float(), 0.99)),
                                            "logits_rel_l2": el["rel_l2"], "logits_cosine": el["cosine"],
                                            "lora_grad_cosine": eg["cosine"], "lora_grad_rel_l2": eg["rel_l2"],
                                            "lora_grad_norm_bf16": float(gb.norm()), "lora_grad_norm_fp8": float(gc.norm())}])

                    # --- X03 weight-space rows on the preregistered layers
                    pn = {id(p): n for n, p in model.named_parameters()}
                    rows = []
                    for lname, m in sorted(x03_mods.items()):
                        A, B = m.lora_A["default"].weight, m.lora_B["default"].weight
                        s = m.scaling["default"]
                        nA, nB = pn[id(A)], pn[id(B)]
                        dW = s * (B.float() @ A.float())
                        w0 = m.base_layer.weight.float()

                        def gw(r):
                            return s * (r["grads"][nB].float() @ A.float() + B.float() @ r["grads"][nA].float())

                        Gb, Gc = gw(rb), gw(rc)
                        e = errs(Gc, Gb)
                        err = float((Gc - Gb).norm())
                        dWn, w0n = float(dW.norm()), float(w0.norm())
                        rows.append({**key, "layer": lname, "deltaW_fro": dWn, "W0_fro": w0n,
                                     "deltaW_rel": dWn / w0n, "GW_norm_bf16": float(Gb.norm()),
                                     "GW_norm_fp8": float(Gc.norm()), "GW_norm_ratio": float(Gc.norm() / Gb.norm()),
                                     "GW_cosine": e["cosine"], "GW_rel_err": e["rel_l2"],
                                     "GW_err_over_deltaW": err / dWn if dWn > 0 else float("nan"),
                                     "GW_err_over_W0": err / w0n,
                                     "gA_cosine": errs(rc["grads"][nA], rb["grads"][nA])["cosine"],
                                     "gB_cosine": errs(rc["grads"][nB], rb["grads"][nB])["cosine"]})
                    W["X03_gradient_alignment"].rows(rows)

                    # --- X04 LoRA grad distributions (every adapter, both arms)
                    rows = []
                    for arm, r in (("bf16_te", rb), ("fp8_te", rc)):
                        for n in names:
                            rows.append({**key, "arm": arm, "param": short(n.rsplit(".lora_", 1)[0]) +
                                         (".lora_A" if "lora_A" in n else ".lora_B"), **tensor_dist(r["grads"][n])})
                    W["X04_grad_dist"].rows(rows)

                    # --- X04 FP8 range: input/weight (E4M3), grad_output (E5M2) at the scale before and after the probe
                    rows = []
                    for n, m in lins:
                        if not RANGE_LAYERS.search(short(n)):
                            continue
                        for role, x, fmax, fmin in (("input", rc_caps.get(n), E4M3_MAX, E4M3_MIN_SUB),
                                                    ("weight", m.weight, E4M3_MAX, E4M3_MIN_SUB),
                                                    ("grad_output", rc_gout.get(n), E5M2_MAX, E5M2_MIN_SUB)):
                            if x is None or role not in sc_before[n]:
                                continue
                            sb, sa = sc_before[n][role], sc_after[n].get(role, float("nan"))
                            st_b, st_a = range_stats(x, sb, fmax, fmin), range_stats(x, sa, fmax, fmin)
                            rows.append({**key, "module": short(n), "tensor": role, "format_max": fmax,
                                         "scale_before": sb, "scale_after": sa,
                                         "amax_obs": st_b["amax_obs"], "amax_limit_before": fmax / sb,
                                         **{f"{k}_before": v for k, v in st_b.items() if k != "amax_obs"},
                                         **{f"{k}_after": v for k, v in st_a.items() if k not in ("amax_obs", "frac_zero")}})
                    W["X04_fp8_range"].rows(rows)

                    # --- X04 isolated FP8 GEMM error per te.Linear (same captured BF16-arm input)
                    rows = []
                    with torch.no_grad():
                        for n, m in lins:
                            x = caps[n]
                            with pol_b.forward_context():
                                yb = m(x)
                            with pol_c.forward_context():
                                yc = m(x)
                            e = errs(yc, yb)
                            rows.append({**key, "module": short(n), "rel_l2": e["rel_l2"], "cosine": e["cosine"],
                                         "linf": e["linf"], "ref_l2": e["ref_l2"]})
                    W["X04_error_by_layer"].rows(rows)
                    del caps, rc_caps, rc_gout, rb, rc
                    meta["runs"].append({**key, "ckpt": str(ck), "seconds": round(time.time() - t0, 1)})
                    print(f"[probe] {key} ok {time.time() - t0:.0f}s", flush=True)
                except Exception as exc:  # keep going; record the failure
                    meta["errors"].append({**key, "ckpt": str(ck), "error": repr(exc)[:500]})
                    print(f"[probe] {key} FAILED {exc!r}", flush=True)
                torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    (out / "probe_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"DONE runs={len(meta['runs'])} errors={len(meta['errors'])}")


if __name__ == "__main__":
    main()

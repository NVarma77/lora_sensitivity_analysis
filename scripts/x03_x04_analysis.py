"""X03 (rank-linked mechanisms) + X04 (precision range diagnostics) analysis. CSV-only, no GPU.

Inputs
  training logs: results/x01_seed*/job-*/*fp16*/train.csv, results/x04_ckpt/*/{train,deltaW,fp8_scaling}.csv
  probe outputs: results/x03x04_probe/job-*/ (scripts/ckpt_probe.py); all job dirs are merged, later jobs
                 win on duplicate (seed, rank, train_mode, update) keys. Probe sections are skipped if absent.
Outputs
  results/x03_summary/: X03_rank_deltaW.csv, X03_gradient_alignment.csv, X03_network.csv, X03_rank_mechanism.png,
                        X03_numbers.md
  results/x04_summary/: X04_fp16_skips.csv, X04_fp16_trace.csv, X04_fp8_scaling.csv, X04_error_by_layer.csv,
                        X04_fp8_range.csv, X04_grad_dist.csv, X04_diagnostic_plots/*.png, X04_numbers.md
Usage: python scripts/x03_x04_analysis.py
"""

import csv
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
O3, O4 = ROOT / "results/x03_summary", ROOT / "results/x04_summary"
PLOTS = O4 / "X04_diagnostic_plots"
RANK_COL = {8: "#2a9d8f", 16: "#1f5fa8", 32: "#c2571a"}
FAILED_JOBS = {"3726169"}  # seed-0 RecursionError job, excluded everywhere


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def wr(p, rows):
    if not rows:
        return
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plt_():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def med(xs):
    xs = [x for x in xs if x == x]
    return statistics.median(xs) if xs else float("nan")


RUN = re.compile(r"-r(\d+)-(\w+?)-s(\d+)-g\d+-(\d+)$")


# ----------------------------------------------------------------------------- X04 logs
def fp16_logs():
    summ, trace = [], []
    dirs = [d for d in ROOT.glob("results/x01_seed*/job-*/*-fp16-*") if d.is_dir()]
    dirs += [d for d in ROOT.glob("results/x04_ckpt/*-fp16-*") if d.is_dir()]
    for d in sorted(dirs):
        m = RUN.search(d.name)
        if not m or m.group(4) in FAILED_JOBS or not (d / "train.csv").exists():
            continue
        tr = rd(d / "train.csv")
        sc = [float(r["scale_before"]) for r in tr]
        skips = sum(r["optimizer_step_skipped"] == "True" for r in tr)
        nonfin = sum(r["grad_finite"] == "False" for r in tr)
        gn = [float(r["grad_norm"]) for r in tr if r["grad_norm"] not in ("", "nan")]
        changes = sum(1 for r in tr if r["scale_before"] != r["scale_after"])
        summ.append({"run_id": d.name, "study": d.parent.parent.name if "x01" in str(d) else "x04_ckpt",
                     "rank": int(m.group(1)), "seed": int(m.group(3)), "attempted_steps": len(tr),
                     "successful_updates": int(tr[-1]["successful_update"]), "skipped_steps": skips,
                     "nonfinite_grad_steps": nonfin, "scale_min": min(sc), "scale_max": max(sc),
                     "scale_changes": changes, "grad_norm_unscaled_max": max(gn), "grad_norm_unscaled_median": med(gn),
                     # FP16 headroom: even if the whole scaled grad norm sat in one element it stays < 65504
                     "scaled_grad_norm_max": max(gn) * max(sc), "fp16_max": 65504.0})
        if "x04_ckpt" in str(d) or int(m.group(3)) == 1:
            for r in tr:
                trace.append({"run_id": d.name, "rank": int(m.group(1)), "seed": int(m.group(3)),
                              "attempted_step": int(r["attempted_step"]), "scale_before": float(r["scale_before"]),
                              "scale_after": float(r["scale_after"]), "skipped": r["optimizer_step_skipped"],
                              "grad_finite": r["grad_finite"], "grad_norm_unscaled": float(r["grad_norm"]),
                              "loss": float(r["loss"])})
    return summ, trace


def fp8_logs():
    rows = []
    for d in sorted(ROOT.glob("results/x04_ckpt/*-fp8_te-*")):
        m = RUN.search(d.name)
        if not (d / "fp8_scaling.csv").exists():
            continue
        for r in rd(d / "fp8_scaling.csv"):
            sc = float(r["scale"])
            fmax = 448.0 if r["direction"] == "scaling_fwd" else 57344.0
            rows.append({"run_id": d.name, "rank": int(m.group(1)), "seed": int(m.group(3)), "update": int(r["update"]),
                         "module": r["module"], "direction": r["direction"], "tensor": r["tensor"],
                         "amax_history_max": float(r["amax_history_max"]), "scale": sc,
                         "format_max": fmax, "scale_times_amax_over_fmax": sc * float(r["amax_history_max"]) / fmax,
                         "history_len": int(r["history_len"])})
    return rows


# ----------------------------------------------------------------------------- probe merge
def probe(name):
    jobs = sorted(ROOT.glob("results/x03x04_probe/job-*"), key=lambda p: int(p.name.split("-")[1]))
    merged = {}
    for j in jobs:
        if not (j / f"{name}.csv").exists():
            continue
        rows = rd(j / f"{name}.csv")
        keys = {(r["seed"], r["rank"], r["train_mode"], r["update"]) for r in rows}
        merged = {k: v for k, v in merged.items() if k not in keys}
        for r in rows:
            merged.setdefault((r["seed"], r["rank"], r["train_mode"], r["update"]), []).append(r)
    out = []
    for k in sorted(merged, key=lambda k: (int(k[0]), int(k[1]), k[2], int(k[3]))):
        for r in merged[k]:
            out.append({c: (float(v) if c not in ("train_mode", "layer", "module", "tensor", "arm", "param") else v)
                        for c, v in r.items()})
    return out


def lidx(mod):
    return int(mod.split(".")[1])


def ptype(mod):
    return mod.split(".")[-1]


# ----------------------------------------------------------------------------- main
def main():
    O3.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    plt = plt_()
    n3, n4 = ["# X03 numbers (generated by scripts/x03_x04_analysis.py)", ""], ["# X04 numbers (generated)", ""]

    # ---------- X04 FP16
    summ, trace = fp16_logs()
    wr(O4 / "X04_fp16_skips.csv", summ)
    wr(O4 / "X04_fp16_trace.csv", trace)
    n4 += [f"FP16 runs: {len(summ)}; attempted steps {sum(r['attempted_steps'] for r in summ)}; skipped "
           f"{sum(r['skipped_steps'] for r in summ)}; nonfinite-grad steps {sum(r['nonfinite_grad_steps'] for r in summ)}; "
           f"loss-scale values seen {sorted({r['scale_min'] for r in summ} | {r['scale_max'] for r in summ})}; "
           f"scale changes {sum(r['scale_changes'] for r in summ)}.",
           f"Max unscaled grad L2 norm {max(r['grad_norm_unscaled_max'] for r in summ):.3f}; max scaled norm "
           f"{max(r['scaled_grad_norm_max'] for r in summ):.0f} (FP16 max 65504; bound on any element).", ""]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    by = defaultdict(list)
    for r in trace:
        by[(r["run_id"], r["rank"], r["seed"])].append(r)
    for (rid, rk, sd), rs in sorted(by.items()):
        if "X04CKPT" not in rid and sd != 1:
            continue
        lab = f"r{rk} s{sd}{' ckpt' if 'X04CKPT' in rid else ''}"
        ax[0].plot([r["attempted_step"] for r in rs], [r["grad_norm_unscaled"] * r["scale_before"] for r in rs],
                   color=RANK_COL[rk], lw=.7, alpha=.8, ls="-" if "X04CKPT" in rid else ":", label=lab)
        ax[1].plot([r["attempted_step"] for r in rs], [r["scale_before"] for r in rs], color=RANK_COL[rk], lw=1,
                   ls="-" if "X04CKPT" in rid else ":")
    ax[0].axhline(65504, color="k", lw=.8, ls="--")
    ax[0].text(10, 65504 * 1.15, "FP16 max 65504", fontsize=8)
    ax[0].set(yscale="log", xlabel="attempted step", ylabel="scaled grad L2 norm (loss scale × ‖g‖)",
              title="(a) FP16 scaled-gradient headroom")
    ax[0].legend(frameon=False, fontsize=7, ncol=2)
    ax[1].set(xlabel="attempted step", ylabel="GradScaler scale", title="(b) loss scale (no change, 0 skips)")
    for a in ax:
        a.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(PLOTS / "fp16_scaler.png", dpi=150)
    plt.close(fig)

    # ---------- X04 FP8 scaling telemetry (training logs)
    f8 = fp8_logs()
    wr(O4 / "X04_fp8_scaling.csv", f8)
    if f8:
        fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
        for i, (direction, tensor) in enumerate((("scaling_fwd", "input"), ("scaling_fwd", "weight"),
                                                 ("scaling_bwd", "grad_output"))):
            sel = [r for r in f8 if r["rank"] == 16 and r["seed"] == 1 and r["direction"] == direction and r["tensor"] == tensor]
            mods = sorted({r["module"] for r in sel}, key=lambda m: (lidx(m), m))
            cmap = plt.get_cmap("viridis")
            for k, mod in enumerate(mods):
                rs = sorted([r for r in sel if r["module"] == mod], key=lambda r: r["update"])
                ax[i].plot([r["update"] for r in rs], [r["amax_history_max"] for r in rs], color=cmap(k / max(1, len(mods) - 1)),
                           lw=1, ls={"q_proj": "-", "v_proj": "--", "down_proj": ":"}[ptype(mod)], label=mod)
            ax[i].set(yscale="log", xlabel="successful update", ylabel="amax over history window",
                      title=f"({'abc'[i]}) {tensor} ({'E4M3' if direction == 'scaling_fwd' else 'E5M2'}), r16 s1")
            ax[i].grid(alpha=.3)
        ax[0].legend(frameon=False, fontsize=6, ncol=2)
        fig.suptitle("FP8 delayed-scaling amax during training (scale = format max / amax, margin 0)", fontsize=10)
        fig.tight_layout()
        fig.savefig(PLOTS / "fp8_amax_training.png", dpi=150)
        plt.close(fig)
        cast = [r for r in f8 if r["scale"] != 1.0]  # scale 1.0 = TE default, tensor never cast (output/grad_input)
        lo = [r for r in cast if r["scale_times_amax_over_fmax"] < 1 - 1e-3]
        hi = [r for r in cast if r["scale_times_amax_over_fmax"] > 1 + 1e-3]
        n4 += [f"FP8 telemetry rows: {len(f8)} ({len(cast)} cast tensors). scale x amax_history_max / format max: "
               f"= 1 in {len(cast) - len(lo) - len(hi)}, < 1 in {len(lo)} (min {min([r['scale_times_amax_over_fmax'] for r in lo] or [1]):.3f}; "
               f"scale still set from a larger amax that has since left the window, i.e. conservative), > 1 in {len(hi)} "
               "(would mean the logged window holds a value above the representable range at the scale in use).", ""]

    # ---------- X03 deltaW from checkpointed runs (all saved updates)
    dw = []
    for d in sorted(ROOT.glob("results/x04_ckpt/X04CKPT-*")):
        m = RUN.search(d.name)
        if not (d / "deltaW.csv").exists():
            continue
        for r in rd(d / "deltaW.csv"):
            dw.append({"run_id": d.name, "rank": int(m.group(1)), "train_mode": m.group(2), "seed": int(m.group(3)),
                       "update": int(r["update"]), "layer": r["layer"], "deltaW_fro": float(r["deltaW_fro"]),
                       "W0_fro": float(r["W0_fro"]), "deltaW_rel": float(r["deltaW_rel"])})
    wr(O3 / "X03_rank_deltaW.csv", dw)
    n3.append("Median ||deltaW||/||W0|| over all q/v layers (deltaW = (alpha/r) B A, alpha = r):")
    for upd in (100, 400, 800):
        cells = []
        for rk in (8, 16, 32):
            for tm in ("bf16_te", "fp8_te", "fp16"):
                v = [r["deltaW_rel"] for r in dw if r["rank"] == rk and r["train_mode"] == tm and r["update"] == upd and r["seed"] == 1]
                if v:
                    cells.append(f"r{rk} {tm} {med(v):.4f}")
        n3.append(f"- u{upd}: " + "; ".join(cells))
    n3.append("")

    # ---------- probe-based sections
    ga, net = probe("X03_gradient_alignment"), probe("X03_network")
    eb, rg, gd = probe("X04_error_by_layer"), probe("X04_fp8_range"), probe("X04_grad_dist")
    for name, rows, o in (("X03_gradient_alignment", ga, O3), ("X03_network", net, O3),
                          ("X04_error_by_layer", eb, O4), ("X04_fp8_range", rg, O4), ("X04_grad_dist", gd, O4)):
        wr(o / f"{name}.csv", rows)
    if not ga:
        print("no probe outputs yet; wrote log-based sections only")
    else:
        seeds = sorted({int(r["seed"]) for r in ga})
        modes = sorted({r["train_mode"] for r in ga})
        n3 += [f"Probe: seeds {seeds}, checkpoint sources {modes}, {len(net)} checkpoints.", "",
               "Per (rank, update): median over layers {0,14,27} x {q,v}, training sources and seeds, of",
               "FP8-vs-BF16 W-space gradient cosine, relative error, and error / ||deltaW||:", "",
               "| rank | update | GW cosine | GW rel err | err/||deltaW|| | err/||W0|| | loss delta (FP8-BF16) | LoRA grad cos |",
               "|---|---|---|---|---|---|---|---|"]
        for rk in (8, 16, 32):
            for u in (0, 100, 400, 800):
                s = [r for r in ga if r["rank"] == rk and r["update"] == u]
                t = [r for r in net if r["rank"] == rk and r["update"] == u]
                if not s:
                    continue
                n3.append(f"| {rk} | {u} | {med([r['GW_cosine'] for r in s]):.4f} | {med([r['GW_rel_err'] for r in s]):.4f} | "
                          f"{med([r['GW_err_over_deltaW'] for r in s]):.3e} | {med([r['GW_err_over_W0'] for r in s]):.3e} | "
                          f"{med([r['loss_delta'] for r in t]):+.5f} | {med([r['lora_grad_cosine'] for r in t]):.4f} |")
        n3.append("")
        # per-seed rank trend for the main normalized quantity (u800, per training source)
        n3.append("Rank trend of GW rel err at u800, per seed x source (median over 6 layers):")
        for sd in seeds:
            for tm in modes:
                vals = []
                for rk in (8, 16, 32):
                    s = [r["GW_rel_err"] for r in ga if r["rank"] == rk and r["update"] == 800 and int(r["seed"]) == sd and r["train_mode"] == tm]
                    vals.append(f"r{rk} {med(s):.4f}" if s else f"r{rk} -")
                n3.append(f"- seed {sd} {tm}: " + ", ".join(vals))
        n3.append("")

        # X03 figure
        fig, ax = plt.subplots(1, 4, figsize=(19, 4))
        mk = {"bf16_te": "o", "fp8_te": "s", "fp16": "^"}
        for rk in (8, 16, 32):
            for u_i, u in enumerate((100, 400, 800)):
                v = [r["deltaW_rel"] for r in dw if r["rank"] == rk and r["update"] == u and r["train_mode"] == "bf16_te"]
                for sd in sorted({r["seed"] for r in dw}):
                    v = [r["deltaW_rel"] for r in dw if r["rank"] == rk and r["update"] == u and r["train_mode"] == "bf16_te" and r["seed"] == sd]
                    if v:
                        ax[0].scatter(u + (rk - 16) * 4, med(v), color=RANK_COL[rk], marker="o" if sd == 1 else "D", s=22,
                                      label=f"r{rk}" if (u == 800 and sd == 1) else None)
        ax[0].set(xlabel="checkpoint (update)", ylabel="median ||ΔW||_F/||W0||_F (q,v layers)",
                  title="(a) adapter update size in W-space (bf16_te runs)")
        ax[0].legend(frameon=False)
        jitter = {8: -0.25, 16: 0, 32: 0.25}
        for j, (col, lab, log) in enumerate((("GW_cosine", "FP8 vs BF16 cosine of W-space gradient", False),
                                              ("GW_rel_err", "‖G_FP8 − G_BF16‖/‖G_BF16‖", False),
                                              ("GW_err_over_deltaW", "‖G_FP8 − G_BF16‖ / ‖ΔW‖  (1/eta units)", True))):
            a = ax[j + 1]
            for r in ga:
                if r["update"] == 0 and col == "GW_err_over_deltaW":
                    continue
                x = [0, 100, 400, 800].index(int(r["update"])) + jitter[int(r["rank"])] + (0.06 if r["seed"] == 2 else 0)
                a.scatter(x, r[col], color=RANK_COL[int(r["rank"])], marker=mk.get(r["train_mode"], "x"), s=10, alpha=.55,
                          edgecolors="none")
            for rk in (8, 16, 32):
                xs, ys = [], []
                for i, u in enumerate((0, 100, 400, 800)):
                    s = [r[col] for r in ga if r["rank"] == rk and r["update"] == u]
                    if s and not (u == 0 and col == "GW_err_over_deltaW"):
                        xs.append(i + jitter[rk])
                        ys.append(med(s))
                a.plot(xs, ys, color=RANK_COL[rk], lw=1.5, label=f"r{rk} median")
            a.set_xticks(range(4), ["u0", "u100", "u400", "u800"])
            a.set(ylabel=lab, title=f"({'bcd'[j]}) {lab.split(' (')[0][:40]}")
            if log:
                a.set_yscale("log")
            a.grid(alpha=.3)
        ax[1].legend(frameon=False, fontsize=7)
        ax[3].text(0.02, 0.02, "markers: ○ bf16_te □ fp8_te △ fp16 trained ckpt;\npoints = layers {0,14,27}×{q,v}, seeds offset",
                   transform=ax[3].transAxes, fontsize=7)
        fig.suptitle("X03: FP8 vs TE-BF16 at identical LoRA parameters, fixed probe batch (no optimizer step); "
                     "G = (α/r)(∇B·A + B·∇A)", fontsize=10)
        fig.tight_layout()
        fig.savefig(O3 / "X03_rank_mechanism.png", dpi=150)
        plt.close(fig)

        # X04 error by layer
        fig, ax = plt.subplots(1, 2, figsize=(13, 4))
        cols = {"q_proj": "#1f5fa8", "k_proj": "#6a8fc7", "v_proj": "#2a9d8f", "o_proj": "#8a5cc2",
                "gate_proj": "#c2571a", "up_proj": "#e09f3e", "down_proj": "#9e2a2b"}
        for i, u in enumerate((0, 800)):
            s = [r for r in eb if r["rank"] == 16 and r["update"] == u]
            for pt, c in cols.items():
                by_l = defaultdict(list)
                for r in s:
                    if ptype(r["module"]) == pt:
                        by_l[lidx(r["module"])].append(r["rel_l2"])
                ls_ = sorted(by_l)
                ax[i].plot(ls_, [med(by_l[l]) for l in ls_], color=c, lw=1.2, marker=".", label=pt)
            ax[i].set(xlabel="decoder layer", ylabel="isolated GEMM ‖y_FP8 − y_BF16‖/‖y_BF16‖", yscale="log",
                      title=f"({'ab'[i]}) FP8 forward error by layer, r16, u{u} (median over sources/seeds)")
            ax[i].grid(alpha=.3, which="both")
        ax[0].legend(frameon=False, fontsize=7, ncol=2)
        fig.tight_layout()
        fig.savefig(PLOTS / "fp8_error_by_layer.png", dpi=150)
        plt.close(fig)

        # X04 range: saturation / top binade / underflow by layer and role
        fig, ax = plt.subplots(1, 3, figsize=(16, 4))
        for i, (metric, lab) in enumerate((("frac_saturated_before", "fraction ≥ format max (clipped)"),
                                           ("frac_top_binade_before", "fraction in top binade (≥ max/2)"),
                                           ("frac_underflow_before", "fraction nonzero → below min subnormal"))):
            for tensor, mkr in (("input", "o"), ("weight", "s"), ("grad_output", "^")):
                for pt, c in (("q_proj", "#1f5fa8"), ("v_proj", "#2a9d8f"), ("down_proj", "#9e2a2b")):
                    by_l = defaultdict(list)
                    for r in rg:
                        if r["tensor"] == tensor and ptype(r["module"]) == pt and r["update"] in (100, 400, 800):
                            by_l[lidx(r["module"])].append(r[metric])
                    if by_l:
                        ls_ = sorted(by_l)
                        ax[i].plot(ls_, [max(med(by_l[l]), 1e-9) for l in ls_], color=c, marker=mkr, lw=.8, ms=4,
                                   label=f"{tensor} {pt}")
            ax[i].set(xlabel="decoder layer", ylabel=lab, yscale="log", title=f"({'abc'[i]}) {lab}")
            ax[i].grid(alpha=.3, which="both")
        ax[0].legend(frameon=False, fontsize=6, ncol=1)
        fig.suptitle("FP8 representable-range use at the probe (scale in effect before the probe pass; u100-800, all ranks; "
                     "1e-9 = none)", fontsize=10)
        fig.tight_layout()
        fig.savefig(PLOTS / "fp8_range_by_layer.png", dpi=150)
        plt.close(fig)

        # numbers
        for t in ("input", "weight", "grad_output"):
            s = [r for r in rg if r["tensor"] == t]
            if s:
                n4.append(f"FP8 range {t}: max frac saturated (before/after scale) {max(r['frac_saturated_before'] for r in s):.2e}/"
                          f"{max(r['frac_saturated_after'] for r in s):.2e}; median top-binade {med([r['frac_top_binade_before'] for r in s]):.2e}; "
                          f"median underflow {med([r['frac_underflow_before'] for r in s]):.2e}; max underflow {max(r['frac_underflow_before'] for r in s):.2e}")
        for u in (0, 100, 400, 800):
            s = [r for r in eb if r["update"] == u]
            if s:
                n4.append(f"Isolated FP8 GEMM rel err u{u}: median {med([r['rel_l2'] for r in s]):.4f}, "
                          f"max {max(r['rel_l2'] for r in s):.4f} ({max(s, key=lambda r: r['rel_l2'])['module']})")
        fz = [r for r in gd if r["arm"] == "fp8_te"]
        bz = [r for r in gd if r["arm"] == "bf16_te"]
        n4.append(f"LoRA grad nonfinite fraction max: fp8 {max(r['frac_nonfinite'] for r in fz):.2e}, bf16 {max(r['frac_nonfinite'] for r in bz):.2e}")
        for u in (0, 100):
            for arm, rows in (("fp8_te", fz), ("bf16_te", bz)):
                for ab in ("lora_A", "lora_B"):
                    s = [r["frac_zero"] for r in rows if r["update"] == u and r["param"].endswith(ab)]
                    if s:
                        n4.append(f"zero-grad fraction u{u} {arm} {ab}: median {med(s):.3f}")
        n4.append("")
    (O3 / "X03_numbers.md").write_text("\n".join(n3) + "\n")
    (O4 / "X04_numbers.md").write_text("\n".join(n4) + "\n")
    print("\n".join(n3 + [""] + n4))


if __name__ == "__main__":
    main()

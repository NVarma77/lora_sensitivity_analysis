"""X01 final figures F1-F4 (handbook §12.8) from manifests/X01_manifest.csv (4 seeds x 3 ranks x 5 modes).

Usage: python scripts/x01_figures.py [--out results/figures]
  F1_loss_curves_r16.png   train (10-update moving avg) and val loss by update at r=16, seed mean with min-max band
  F2_heatmap.png           3 ranks x 5 modes mean final val loss, annotated n / failures, plus gap vs FP32
  F3_fp8_interaction.png   paired FP8 - TE BF16 (and BF16 - FP32) val loss delta vs rank, every seed shown
  F4_efficiency.png        val loss vs wall time (r16) + tokens/s and peak memory table
  F4_efficiency.csv        numbers in the F4 table
CSV-only, no GPU.
"""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
COLORS = {"fp32": "#2a78d6", "bf16": "#eb6834", "fp16": "#1baf7a", "bf16_te": "#eda100", "fp8_te": "#e87ba4"}
LABELS = {"fp32": "FP32", "bf16": "BF16 AMP", "fp16": "FP16 AMP", "bf16_te": "TE BF16 (ctrl)", "fp8_te": "TE FP8"}
MODES = list(COLORS)
RANKS = (8, 16, 32)
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
GiB = 1024 ** 3


def rd(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def style(ax, title, ylabel, xlabel="successful optimizer updates"):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.tick_params(colors=INK2, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def mavg(y, k=10):
    return [sum(y[max(0, i - k + 1): i + 1]) / len(y[max(0, i - k + 1): i + 1]) for i in range(len(y))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures")
    out = ROOT / ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    man = rd(ROOT / "manifests/X01_manifest.csv")
    runs = {}
    for m in man:
        d = ROOT / m["artifact_path"]
        runs[(int(m["rank"]), m["mode"], int(m["seed"]))] = {
            "status": m["status"], "final": float(m["final_val_loss"]) if m["final_val_loss"] else None,
            "eval": rd(d / "eval.csv"), "train": rd(d / "train.csv"), "run": json.loads((d / "run.json").read_text())}
    seeds = sorted({k[2] for k in runs})

    # ---------------- F1
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.4), facecolor=SURFACE)
    for mode in MODES:
        rs = [runs[(16, mode, s)] for s in seeds if (16, mode, s) in runs]
        tr = [mavg([float(r["loss"]) for r in x["train"]]) for x in rs]
        n = min(len(t) for t in tr)
        xs = list(range(1, n + 1))
        mean = [statistics.mean(t[i] for t in tr) for i in range(n)]
        ax[0].plot(xs, mean, color=COLORS[mode], lw=1.1, label=LABELS[mode])
        ax[0].fill_between(xs, [min(t[i] for t in tr) for i in range(n)], [max(t[i] for t in tr) for i in range(n)],
                           color=COLORS[mode], alpha=.12, lw=0)
        ev = [[(int(r["successful_update"]), float(r["val_loss"])) for r in x["eval"]] for x in rs]
        ups = [u for u, _ in ev[0]]
        vals = [[dict(e)[u] for e in ev] for u in ups]
        ax[1].plot(ups, [statistics.mean(v) for v in vals], color=COLORS[mode], lw=1.3, marker="o", ms=2.5, label=LABELS[mode])
        ax[1].fill_between(ups, [min(v) for v in vals], [max(v) for v in vals], color=COLORS[mode], alpha=.15, lw=0)
    style(ax[0], "Train loss (10-update moving avg), r=16", "train loss (nats/token)")
    style(ax[1], "Validation loss, r=16", "val loss (nats/token)")
    ax[0].set_ylim(2.05, 2.6)
    ax[1].set_ylim(2.14, 2.42)
    ins = ax[1].inset_axes([0.45, 0.4, 0.5, 0.45])
    for mode in MODES:
        rs = [runs[(16, mode, s)] for s in seeds]
        ev = [[(int(r["successful_update"]), float(r["val_loss"])) for r in x["eval"] if int(r["successful_update"]) >= 400] for x in rs]
        ups = [u for u, _ in ev[0]]
        ins.plot(ups, [statistics.mean(dict(e)[u] for e in ev) for u in ups], color=COLORS[mode], lw=1.2, marker="o", ms=2)
    ins.set_title("updates 400-800 (zoom)", fontsize=7)
    ins.tick_params(labelsize=6)
    ins.grid(True, color=GRID, lw=.5)
    ax[0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"F1. Does precision change convergence? Qwen2.5-1.5B + LoRA r=16, mean of seeds {seeds}, band = min-max",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(out / "F1_loss_curves_r16.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # ---------------- F2
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), facecolor=SURFACE)
    mean = [[statistics.mean(runs[(r, m, s)]["final"] for s in seeds if runs.get((r, m, s), {}).get("final")) for m in MODES] for r in RANKS]
    for k, (mat, title, cmap, fmt) in enumerate((
            (mean, "Mean final val loss (nats)", "Blues", "{:.4f}"),
            ([[v - row[0] for v in row] for row in mean], "Mean gap vs FP32, same rank (nats)", "Oranges", "{:+.4f}"))):
        im = ax[k].imshow(mat, cmap=cmap, aspect="auto")
        for i, r in enumerate(RANKS):
            for j, m in enumerate(MODES):
                n = sum(1 for s in seeds if runs.get((r, m, s), {}).get("status") == "COMPLETED")
                fail = sum(1 for s in seeds if (r, m, s) in runs and runs[(r, m, s)]["status"] != "COMPLETED")
                ax[k].text(j, i, fmt.format(mat[i][j]) + f"\nn={n}, fail={fail}", ha="center", va="center", fontsize=7.5,
                           color="white" if im.norm(mat[i][j]) > .6 else INK)
        ax[k].set_xticks(range(len(MODES)), [LABELS[m] for m in MODES], fontsize=8)
        ax[k].set_yticks(range(3), [f"r={r}" for r in RANKS], fontsize=8)
        ax[k].set_title(title, loc="left", fontsize=10, fontweight="bold")
    fig.suptitle("F2. Does rank change precision sensitivity? 800 updates, 4 seeds per cell, 0 failures", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "F2_heatmap.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # ---------------- F3
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), facecolor=SURFACE)
    for k, (a, b, title) in enumerate((("fp8_te", "bf16_te", "TE FP8 − TE BF16 (format effect)"),
                                       ("bf16", "fp32", "BF16 AMP − FP32"))):
        for r_i, r in enumerate(RANKS):
            d = [runs[(r, a, s)]["final"] - runs[(r, b, s)]["final"] for s in seeds]
            for s_i, (s, v) in enumerate(zip(seeds, d)):
                ax[k].scatter(r_i + (s_i - 1.5) * 0.06, v, color=COLORS[a], s=22, zorder=3, edgecolor="white", lw=.5)
            mu, sd = statistics.mean(d), statistics.stdev(d)
            ax[k].errorbar(r_i + 0.25, mu, yerr=sd, color=INK, capsize=3, marker="_", ms=12, lw=1)
            ax[k].text(r_i + 0.3, mu, f"{mu:+.4f}±{sd:.4f}", fontsize=7.5, va="center", color=INK2)
        ax[k].axhline(0, color=INK2, lw=.7)
        ax[k].set_xticks(range(3), [f"r={r}" for r in RANKS])
        ax[k].set_xlim(-.4, 2.9)
        style(ax[k], title, "paired Δ final val loss (nats)", "LoRA rank")
    ax[1].set_ylim(-0.002, 0.011)
    ax[0].set_ylim(-0.002, 0.011)
    fig.suptitle("F3. Rank × precision interaction? Paired within seed (same data order and init); dots = seeds, bar = mean ± sd",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "F3_fp8_interaction.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    # ---------------- F4
    eff = []
    for r in RANKS:
        for m in MODES:
            st, pk, wall = [], [], []
            for s in seeds:
                x = runs[(r, m, s)]
                st.append(statistics.median(float(t["step_seconds"]) for t in x["train"][20:]))
                pk.append(x["run"]["peak_allocated_bytes"] / GiB)
                wall.append(float(x["eval"][-1]["wall_seconds"]))
            eff.append({"rank": r, "mode": m, "seeds": len(seeds), "step_s_median": round(statistics.mean(st), 4),
                        "tokens_per_s": round(32 * 511 / statistics.mean(st)),
                        "peak_alloc_GiB": round(statistics.mean(pk), 2), "wall_min_800upd_incl_eval": round(statistics.mean(wall) / 60, 1),
                        "final_val_loss_mean": round(statistics.mean(runs[(r, m, s)]["final"] for s in seeds), 4)})
    with open(out / "F4_efficiency.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(eff[0]))
        w.writeheader()
        w.writerows(eff)
    fig = plt.figure(figsize=(13, 4.4), facecolor=SURFACE)
    ax = fig.add_axes([0.06, 0.12, 0.42, 0.7])
    for m in MODES:
        rs = [runs[(16, m, s)] for s in seeds]
        ups = [int(e["successful_update"]) for e in rs[0]["eval"]]
        t = [statistics.mean(float(x["eval"][i]["wall_seconds"]) for x in rs) / 60 for i in range(len(ups))]
        v = [statistics.mean(float(x["eval"][i]["val_loss"]) for x in rs) for i in range(len(ups))]
        ax.plot(t, v, color=COLORS[m], marker="o", ms=2.5, lw=1.3, label=LABELS[m])
    ax.set_ylim(2.14, 2.42)
    style(ax, "Val loss vs wall time, r=16 (1 GH200, incl. eval)", "val loss (nats/token)", "minutes")
    ax.legend(frameon=False, fontsize=8)
    tx = fig.add_axes([0.53, 0.02, 0.45, 0.8])
    tx.axis("off")
    cells = [[f"r{e['rank']}", LABELS[e["mode"]], f"{e['tokens_per_s']:,}", f"{e['peak_alloc_GiB']:.1f}", f"{e['final_val_loss_mean']:.4f}"]
             for e in eff]
    tb = tx.table(cellText=cells, colLabels=["rank", "mode", "train tok/s", "peak alloc GiB", "val loss"], loc="center",
                  cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(7)
    tb.scale(1, 1.05)
    tx.set_title("Training throughput (median step after 20, mean over seeds) and memory", fontsize=9, loc="left")
    fig.suptitle("F4. Efficiency vs quality. FP32 = true FP32 GEMMs (TF32 off). X01 cells ran 4 per node (1 per GPU, shared CPU/host);\n"
                 "isolated single-run timings are in results/x05 (bench). Peak alloc = model + adapters + grads + AdamW + activations.",
                 fontsize=9, y=0.995)
    fig.savefig(out / "F4_efficiency.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)
    for e in eff:
        print(e)


if __name__ == "__main__":
    main()

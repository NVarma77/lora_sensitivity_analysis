"""Combine X01 stand-in runs across seeds: final val loss per (rank, mode), and paired gaps.

Usage: python scripts/aggregate_seeds.py [RUN_DIR ...] --out DIR
Default RUN_DIRs: results/x01_seed*/job-*/P2PILOT-*. Only COMPLETED runs at the most common
update budget are used; a later job for the same (rank, mode, seed) replaces an earlier one.

Gaps are paired by seed (same seed = same data order and LoRA init): gap = val_loss(mode) -
val_loss(reference) per seed, then mean +- sample std over seeds. Reported against FP32 and against
the backend-matched TE BF16 control. With n < 3 seeds the spread is not meaningful.

Writes seed_summary.md and seed_gaps.png to --out.
"""

import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_pilots import COLORS, GRID, INK, INK2, LABELS, ORDER, SURFACE  # noqa: E402


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def load(d):
    d = Path(d)
    cfg = json.loads((d / "config.json").read_text())
    run = json.loads((d / "run.json").read_text())
    ev = read_csv(d / "eval.csv")
    tr = [t for t in read_csv(d / "train.csv") if t["optimizer_step_skipped"] == "False"]
    warm = [t for t in tr if int(t["successful_update"]) > 5]
    tps = statistics.median(float(t["loss_denominator"]) / float(t["step_seconds"]) for t in warm) if warm else None
    return {"dir": d, "mode": cfg["precision"]["mode"], "rank": cfg["method"]["rank"],
            "alpha": cfg["method"]["alpha"], "seed": cfg["training"]["seed"], "updates": cfg["training"]["updates"],
            "status": run["status"], "job": int(run["environment"].get("slurm_job_id") or 0),
            "val": float(ev[-1]["val_loss"]) if ev else None, "tps": tps, "skipped": run.get("skipped_steps")}


def ms(xs):
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:+.4f}"
    return f"{statistics.mean(xs):+.4f} ± {statistics.stdev(xs):.4f}"


def mean_sd(xs):
    if not xs:
        return "-"
    return f"{statistics.mean(xs):.4f}" + (f" ± {statistics.stdev(xs):.4f}" if len(xs) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dirs = a.runs or sorted(str(p) for p in Path("results").glob("x01_seed*/job-*/P2PILOT-*") if p.is_dir())
    runs = [load(d) for d in dirs]
    done = [r for r in runs if r["status"] == "COMPLETED" and r["val"] is not None]
    if not done:
        sys.exit("no COMPLETED runs found")
    budget = collections.Counter(r["updates"] for r in done).most_common(1)[0][0]
    cells = {}
    for r in sorted(done, key=lambda r: r["job"]):
        if r["updates"] == budget:
            cells[(r["rank"], r["mode"], r["seed"])] = r  # later job wins
    ranks = sorted({k[0] for k in cells})
    modes = [m for m in ORDER if any(k[1] == m for k in cells)]
    seeds = sorted({k[2] for k in cells})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    def gaps(rank, mode, ref):
        return [cells[(rank, mode, s)]["val"] - cells[(rank, ref, s)]["val"]
                for s in seeds if (rank, mode, s) in cells and (rank, ref, s) in cells]

    excluded = [r for r in runs if r not in cells.values()]
    md = ["# X01 stand-in: results across seeds", "",
          f"Stand-in runner (ADR-001), not official X01 cells. {budget} updates, seeds {seeds}, "
          f"{len(cells)} runs. Values are mean ± sample std over seeds; gaps are paired by seed "
          "(positive = worse than the reference).", ""]
    if len(seeds) < 3:
        md += [f"**Only {len(seeds)} seed(s): spreads below are not meaningful yet.**", ""]
    for rank in ranks:
        alphas = sorted({c["alpha"] for k, c in cells.items() if k[0] == rank})
        md += [f"## Rank {rank} (alpha {', '.join(map(str, alphas))})", "",
               "| mode | n seeds | final val loss | gap vs FP32 | gap vs TE BF16 | median tokens/s | skipped (total) |",
               "|---|---|---|---|---|---|---|"]
        for m in modes:
            cs = [cells[(rank, m, s)] for s in seeds if (rank, m, s) in cells]
            if not cs:
                continue
            tps = [c["tps"] for c in cs if c["tps"]]
            md.append(
                f"| {m} | {len(cs)} | {mean_sd([c['val'] for c in cs])} | "
                f"{ms(gaps(rank, m, 'fp32')) if m != 'fp32' else '0'} | "
                f"{ms(gaps(rank, m, 'bf16_te')) if m != 'bf16_te' else '0'} | "
                f"{statistics.mean(tps):,.0f} | {sum(c['skipped'] or 0 for c in cs)} |")
        md.append("")
    md += ["## Runs used", ""] + [f"- `{c['dir']}`" for c in cells.values()]
    if excluded:
        md += ["", "Not used (failed, other budget, or replaced by a later job):", ""] + \
              [f"- `{r['dir']}` ({r['status']}, {r['updates']} updates)" for r in excluded]
    (out / "seed_summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # Figure: per-seed val-loss gap vs FP32, one panel per rank, mean marked.
    fig, axes = plt.subplots(1, len(ranks), figsize=(4.2 * len(ranks), 3.6), facecolor=SURFACE, sharey=True,
                             squeeze=False)
    others = [m for m in modes if m != "fp32"]
    for ax, rank in zip(axes[0], ranks):
        ax.set_facecolor(SURFACE)
        ax.axhline(0, color=INK2, linewidth=1)
        for i, m in enumerate(others):
            g = gaps(rank, m, "fp32")
            if not g:
                continue
            ax.scatter([i] * len(g), g, color=COLORS[m], s=28, zorder=3, alpha=0.85)
            ax.hlines(statistics.mean(g), i - 0.25, i + 0.25, color=COLORS[m], linewidth=2.5, zorder=4)
        ax.set_xticks(range(len(others)), [LABELS[m] for m in others], rotation=20, ha="right", fontsize=8,
                      color=INK)
        ax.set_title(f"r={rank}", color=INK, fontsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(colors=INK2)
    axes[0][0].set_ylabel("val loss − FP32 (nats), per seed", color=INK2)
    fig.suptitle(f"Final val-loss gap vs FP32, paired by seed ({len(seeds)} seed(s), {budget} updates)",
                 color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "seed_gaps.png", dpi=150, facecolor=SURFACE)


if __name__ == "__main__":
    main()

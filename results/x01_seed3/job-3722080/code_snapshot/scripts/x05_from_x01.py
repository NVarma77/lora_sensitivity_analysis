"""X05 (preliminary): training throughput and memory read back from completed X01 stand-in runs.

Usage: python scripts/x05_from_x01.py [RUN_DIR ...] --out DIR
Default RUN_DIRs: results/x01_seed*/job-*/P2PILOT-*. Only COMPLETED runs are used.

Per run, steady-state step time = median of train.csv `step_seconds` over successful updates
after the first --skip updates (CUDA-synchronised wall time of one optimizer update: 4 micro-
batches fwd+bwd, unscale, clip, AdamW; evaluation is outside the timed region). Tokens/s =
global_batch * seq_len / step time (input tokens processed, not loss targets). Memory = run.json
peak_allocated / peak_reserved bytes over the whole run, which includes evaluation.

Caveats, written into the report: the X01 jobs ran 4 cells at once on one 4-GPU GH200 node (one
cell per GPU, each GPU with its own Grace CPU) and the runner syncs once per microbatch to log the
loss, so these are "as trained" numbers. scripts/x05_bench.py measures the same cells in isolation.

Writes x05_from_x01.md and x05_from_x01.csv to --out.
"""

import argparse
import collections
import csv
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_pilots import LABELS, ORDER  # noqa: E402

GB = 1e9


def run_stats(d: Path, skip: int):
    cfg = json.loads((d / "config.json").read_text())
    run = json.loads((d / "run.json").read_text())
    if run.get("status") != "COMPLETED":
        return None
    with open(d / "train.csv") as f:
        rows = [r for r in csv.DictReader(f) if r["optimizer_step_skipped"] == "False"]
    steps = [float(r["step_seconds"]) for r in rows if int(r["successful_update"]) > skip]
    if len(steps) < 10:
        return None
    t = cfg["training"]
    tokens = t["global_batch_sequences"] * t["seq_len"]
    med = statistics.median(steps)
    return {
        "run_id": cfg["run_id"], "mode": cfg["precision"]["mode"], "rank": cfg["method"]["rank"],
        "seed": t["seed"], "updates": run["successful_updates"], "job": run["environment"].get("slurm_job_id"),
        "host": run["environment"].get("hostname"),
        "step_s_median": med, "step_s_p10": statistics.quantiles(steps, n=10)[0],
        "step_s_p90": statistics.quantiles(steps, n=10)[-1], "tokens_per_s": tokens / med,
        "peak_alloc_GB": run["peak_allocated_bytes"] / GB, "peak_reserved_GB": run["peak_reserved_bytes"] / GB,
    }


def mean_sd(xs):
    return (statistics.mean(xs), statistics.stdev(xs) if len(xs) > 1 else float("nan"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", nargs="*")
    p.add_argument("--out", required=True)
    p.add_argument("--skip", type=int, default=20, help="ignore the first N successful updates (warm-up)")
    a = p.parse_args(argv)
    dirs = [Path(x) for x in a.runs] or sorted(Path("results").glob("x01_seed*/job-*/P2PILOT-*"))
    stats = [s for s in (run_stats(d, a.skip) for d in dirs if (d / "run.json").exists()) if s]
    if not stats:
        raise SystemExit("no completed runs found")
    # a later job for the same (rank, mode, seed) replaces an earlier one
    latest = {}
    for s in sorted(stats, key=lambda s: int(s["job"] or 0)):
        latest[(s["rank"], s["mode"], s["seed"])] = s
    stats = list(latest.values())

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "x05_from_x01.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(stats[0]))
        w.writeheader()
        w.writerows(sorted(stats, key=lambda s: (s["rank"], ORDER.index(s["mode"]), s["seed"])))

    by = collections.defaultdict(list)
    for s in stats:
        by[(s["rank"], s["mode"])].append(s)
    ranks = sorted({k[0] for k in by})
    modes = [m for m in ORDER if any(k[1] == m for k in by)]
    lines = [
        "# X05 (preliminary): throughput and memory from X01 stand-in runs",
        "",
        f"Source: {len(stats)} COMPLETED runs ({', '.join(sorted({s['run_id'].rsplit('-', 1)[-1] for s in stats}))}). "
        f"Step time = median `step_seconds` after update {a.skip}; tokens/s = 32 x 512 / step time. "
        "Mean +- sd over seeds (n per cell in brackets).",
        "",
        "**As-trained numbers, not an isolated benchmark:** 4 cells ran at once per node (one per GPU) and the "
        "runner syncs once per microbatch to log the loss. See `scripts/x05_bench.py` for isolated timing.",
        "",
    ]
    for r in ranks:
        ref32 = statistics.mean(s["tokens_per_s"] for s in by.get((r, "fp32"), [])) if by.get((r, "fp32")) else None
        refte = statistics.mean(s["tokens_per_s"] for s in by.get((r, "bf16_te"), [])) if by.get((r, "bf16_te")) else None
        lines += [f"## r = {r}", "",
                  "| mode | n | step time (s) | tokens/s | vs FP32 | vs TE BF16 | peak alloc (GB) | peak reserved (GB) |",
                  "|---|---|---|---|---|---|---|---|"]
        for m in modes:
            cell = by.get((r, m))
            if not cell:
                continue
            st, sts = mean_sd([s["step_s_median"] for s in cell])
            tp, tps = mean_sd([s["tokens_per_s"] for s in cell])
            pa = statistics.mean(s["peak_alloc_GB"] for s in cell)
            pr = statistics.mean(s["peak_reserved_GB"] for s in cell)
            v32 = f"{tp / ref32:.2f}x" if ref32 else "-"
            vte = f"{tp / refte:.2f}x" if refte else "-"
            lines.append(f"| {LABELS.get(m, m)} | {len(cell)} | {st:.3f} +- {sts:.3f} | {tp:,.0f} +- {tps:,.0f} | "
                         f"{v32} | {vte} | {pa:.1f} | {pr:.1f} |")
        lines.append("")
    (out / "x05_from_x01.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

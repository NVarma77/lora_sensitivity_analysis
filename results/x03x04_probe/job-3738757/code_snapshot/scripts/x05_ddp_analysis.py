"""X05 DDP strong scaling: summarise results/x05_ddp/job-<id>/X05-r16-<mode>-g<G>-rep<R>/.

Usage: python scripts/x05_ddp_analysis.py results/x05_ddp/job-<id> [--warmup 30]

Per run: median step_seconds over updates > warmup (rank-0 wall time of one optimizer update, CUDA-synced,
so it includes waiting for the gradient all-reduce). Throughput = global_batch x seq_len / step time,
the same convention as x05_bench (tokens per second for the whole job, not per GPU).
Per (mode, G): mean +- sample std over repeats; speed-up vs G=1 of the same mode; efficiency = speed-up / G;
FP8 vs TE BF16 at each G.
Correctness: DDP must not change the maths. Per mode and repeat, max |train loss(G) - train loss(G=1)| over
all updates and the final val-loss difference. Expect ~1e-3 or less (reduction order, bf16/fp8 rounding).
Writes x05_ddp.md (and x05_ddp.png if matplotlib is present) into the job dir.
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

PAT = re.compile(r"X05-r16-(?P<mode>\w+?)-g(?P<g>\d+)-rep(?P<rep>\d+)$")
LABEL = {"bf16": "BF16 AMP", "bf16_te": "TE BF16", "fp8_te": "TE FP8"}


def load(run):
    cfg = json.loads((run / "config.json").read_text())
    st = json.loads((run / "run.json").read_text())
    rows = list(csv.DictReader(open(run / "train.csv")))
    ev = list(csv.DictReader(open(run / "eval.csv")))
    return cfg, st, rows, ev


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("job_dir")
    ap.add_argument("--warmup", type=int, default=30)
    a = ap.parse_args()
    job = Path(a.job_dir)
    runs, problems = {}, []
    for d in sorted(job.iterdir()):
        m = PAT.match(d.name)
        if not m or not d.is_dir():
            continue
        key = (m["mode"], int(m["g"]), int(m["rep"]))
        try:
            cfg, st, rows, ev = load(d)
        except FileNotFoundError as e:
            problems.append("%s: missing %s" % (d.name, Path(e.filename).name))
            continue
        if st.get("status") != "COMPLETED" or st.get("world_size") != key[1]:
            problems.append("%s: status %s, world_size %s" % (d.name, st.get("status"), st.get("world_size")))
            continue
        if st.get("skipped_steps"):
            problems.append("%s: %s skipped steps" % (d.name, st["skipped_steps"]))
        tr = cfg["training"]
        tok = tr["global_batch_sequences"] * tr["seq_len"]
        steps = [float(r["step_seconds"]) for r in rows if int(r["successful_update"]) > a.warmup]
        step = statistics.median(steps)
        runs[key] = {"tok_s": tok / step, "step": step, "peak_gb": st["peak_allocated_bytes"] / 1e9,
                     "loss": {int(r["successful_update"]): float(r["loss"]) for r in rows},
                     "val": float(ev[-1]["val_loss"]), "n": len(steps)}

    modes = [m for m in ("bf16", "bf16_te", "fp8_te") if any(k[0] == m for k in runs)]
    gs = sorted({k[1] for k in runs})
    agg = {}
    for mode in modes:
        for g in gs:
            xs = [r["tok_s"] for k, r in runs.items() if k[0] == mode and k[1] == g]
            if xs:
                agg[(mode, g)] = (statistics.mean(xs), sd(xs), len(xs),
                                  max(r["peak_gb"] for k, r in runs.items() if k[0] == mode and k[1] == g))

    out = ["# X05: DDP strong scaling (LoRA r16, global batch 32 x 512, micro 8)", "",
           "Job dir `%s`. Step time = median over updates > %d of the rank-0 synced update time. "
           "Tokens/s for the whole job (all GPUs). Mean +- sd over repeats (n)." % (job, a.warmup), "",
           "| mode | GPUs | n | tokens/s | speed-up vs 1 GPU | efficiency | vs TE BF16 | peak alloc (GB, max over ranks) |",
           "|---|---|---|---|---|---|---|---|"]
    for mode in modes:
        for g in gs:
            if (mode, g) not in agg:
                continue
            mu, s, n, pk = agg[(mode, g)]
            base = agg.get((mode, 1), (None,))[0]
            ctrl = agg.get(("bf16_te", g), (None,))[0]
            sp = mu / base if base else None
            out.append("| %s | %d | %d | %s +- %s | %s | %s | %s | %.1f |" % (
                LABEL[mode], g, n, format(round(mu), ","), format(round(s), ","),
                "%.2fx" % sp if sp else "-", "%.0f%%" % (100 * sp / g) if sp else "-",
                "%.2fx" % (mu / ctrl) if ctrl else "-", pk))

    out += ["", "## Correctness: does DDP change the training trajectory?", "",
            "| mode | rep | GPUs | max abs train-loss diff vs 1 GPU | final val loss | val diff vs 1 GPU |",
            "|---|---|---|---|---|---|"]
    worst = 0.0
    for (mode, g, rep), r in sorted(runs.items()):
        ref = runs.get((mode, 1, rep))
        if not ref:
            continue
        common = set(r["loss"]) & set(ref["loss"])
        dl = max(abs(r["loss"][u] - ref["loss"][u]) for u in common) if common else float("nan")
        dv = r["val"] - ref["val"]
        if g > 1 and mode != "fp8_te":
            worst = max(worst, abs(dv))
        out.append("| %s | %d | %d | %.2e | %.5f | %+.5f |" % (LABEL[mode], rep, g, dl, r["val"], dv))
    out += ["", "Largest |val diff| across GPU counts, BF16 modes: %.5f nats (%s)." % (
        worst, "OK, < 0.002" if worst < 0.002 else "CHECK: DDP changes the result"),
            "", "TE FP8 is excluded from that check on purpose: with no fp8_group, each rank keeps its own "
            "delayed-scaling amax history, built from G-times fewer microbatches per update, and ranks > 0 start "
            "cold (no eval pass). FP8 numerics therefore depend on G by construction; the FP8 rows show by how "
            "much. X05 measures throughput, not FP8 accuracy (that is X01/X07, single GPU)."]
    expected = {(m, g, r) for m in ("bf16", "bf16_te", "fp8_te") for g in (1, 2, 4) for r in (1, 2, 3)}
    missing = sorted(expected - set(runs))
    if missing or problems:
        out += ["", "## Problems", ""] + ["- missing or failed: %s-g%d-rep%d" % k for k in missing] + \
               ["- " + p for p in problems]
    (job / "x05_ddp.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    col = {"bf16": "#13212E", "bf16_te": "#2F6FB0", "fp8_te": "#D9661F"}
    for mode in modes:
        xs = [g for g in gs if (mode, g) in agg]
        ax[0].errorbar(xs, [agg[(mode, g)][0] for g in xs], [agg[(mode, g)][1] for g in xs],
                       marker="o", color=col[mode], label=LABEL[mode], capsize=3)
        if (mode, 1) in agg:
            ax[1].plot(xs, [agg[(mode, g)][0] / agg[(mode, 1)][0] for g in xs], marker="o", color=col[mode],
                       label=LABEL[mode])
    ax[1].plot(gs, gs, "k:", lw=1, label="ideal")
    ax[0].set(xlabel="GPUs", ylabel="tokens/s", title="Throughput", xticks=gs)
    ax[1].set(xlabel="GPUs", ylabel="speed-up vs 1 GPU", title="Strong scaling", xticks=gs)
    for x in ax:
        x.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(job / "x05_ddp.png", dpi=140)


if __name__ == "__main__":
    main()

"""X05: isolated training-throughput and memory benchmark for the X01 precision modes.

Runs the X01 training update (same model, LoRA, loss, precision policy and AdamW as
src/pilot_runner.py) without logging syncs, evaluation or concurrent cells, and times it with
CUDA events. One process = one (mode, rank); it sweeps microbatch sizes at a fixed global batch
(32 x 512), so larger microbatches mean larger GEMMs (M = micro x 512): the regime where FP8
could pay off (handbook H2). Model weights are trained for warmup+timed updates per microbatch
(the timing does not depend on the weights; FP16 skipped steps are counted and reported).

Bench:      python scripts/x05_bench.py --mode fp8_te --rank 16 --out results/x05/job-X [--micros "8 16 32"]
Summarise:  python scripts/x05_bench.py --summarize results/x05/job-X [more dirs]
Bench writes <out>/<mode>-r<rank>-rep<k>.json; summarise writes x05_bench.md / .csv / .png.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GB = 1e9


# ----- benchmark (GPU) --------------------------------------------------------


def bench_one(model, policy, opt, trainable, data, micro, args, device):
    import torch

    from pilot_runner import loss_sum

    accum = args.global_batch // micro
    denom = args.global_batch * (args.seq_len - 1)
    gen = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(data), generator=gen)
    cursor = 0
    times, fwdbwd, optim = [], [], []
    skipped = 0
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for i in range(args.warmup + args.timed):
        idx = order[cursor * args.global_batch : (cursor + 1) * args.global_batch]
        cursor += 1
        batch = data[idx].to(device, non_blocking=True)
        e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        e0.record()
        opt.zero_grad(set_to_none=True)
        for m in range(accum):
            ids = batch[m * micro : (m + 1) * micro]
            with policy.forward_context():
                s, _ = loss_sum(model, ids)
            policy.backward(s / denom)
        e1.record()
        policy.unscale_once_if_needed(opt)
        torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
        rec = policy.optimizer_step_and_update_scaler(opt)
        e2.record()
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        if i >= args.warmup:
            times.append(wall)
            fwdbwd.append(e0.elapsed_time(e1) / 1e3)
            optim.append(e1.elapsed_time(e2) / 1e3)
            skipped += int(rec.optimizer_step_skipped)
    q = statistics.quantiles(times, n=10)
    med = statistics.median(times)
    return {
        "micro": micro, "accum": accum, "status": "OK",
        "step_s_median": med, "step_s_p10": q[0], "step_s_p90": q[-1],
        "fwdbwd_s_median": statistics.median(fwdbwd), "opt_s_median": statistics.median(optim),
        "tokens_per_s": args.global_batch * args.seq_len / med,
        "peak_alloc_GB": torch.cuda.max_memory_allocated() / GB,
        "peak_reserved_GB": torch.cuda.max_memory_reserved() / GB,
        "skipped_in_timed": skipped, "timed_updates": args.timed,
    }


def run_bench(args):
    import torch

    sys.path.insert(0, str(ROOT / "src"))
    import pilot_runner as pr
    from precision import build_precision_policy
    from transformers import AutoTokenizer

    device = torch.device("cuda")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rep = args.rep
    path = out / f"{args.mode}-r{args.rank}-rep{rep}.json"
    if path.exists():
        raise SystemExit(f"{path} exists; never overwrite a result (pass another --rep)")

    tok = AutoTokenizer.from_pretrained(pr.MODEL_ID, revision=pr.MODEL_REVISION)
    data = pr.build_dataset(tok, args.seq_len, args.max_train_tokens, 128)["train"]
    policy = build_precision_policy(args.mode)
    model, _ = pr.build_model(args.mode, args.rank, args.targets.split(","), args.seed, device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0, fused=False, foreach=False)
    weights_GB = torch.cuda.memory_allocated() / GB

    result = {
        "mode": args.mode, "rank": args.rank, "rep": rep, "global_batch": args.global_batch,
        "seq_len": args.seq_len, "warmup": args.warmup, "timed": args.timed, "weights_GB": weights_GB,
        "environment": pr.environment(), "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "argv": sys.argv, "results": [],
    }
    for micro in [int(m) for m in args.micros.split()]:
        if args.global_batch % micro:
            raise SystemExit(f"micro {micro} does not divide global batch {args.global_batch}")
        try:
            r = bench_one(model, policy, opt, trainable, data, micro, args, device)
        except torch.cuda.OutOfMemoryError as exc:
            r = {"micro": micro, "accum": args.global_batch // micro, "status": "OOM", "error": str(exc)[:300]}
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
        result["results"].append(r)
        print(json.dumps({"mode": args.mode, "rank": args.rank, **{k: r[k] for k in r if k != "error"}}), flush=True)
        path.write_text(json.dumps(result, indent=2, default=str) + "\n")
    return 0


# ----- summary (CPU) -----------------------------------------------------------


def load_rows(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob("*-r*-rep*.json")):
            res = json.loads(f.read_text())
            for r in res["results"]:
                rows.append({"mode": res["mode"], "rank": res["rank"], "rep": res["rep"],
                             "job": res["environment"].get("slurm_job_id"),
                             "gpu": res.get("cuda_visible_devices"), "weights_GB": res["weights_GB"], **r})
    return rows


def summarize(rows):
    """Mean over repeats per (rank, micro, mode); speed ratios vs FP32 and TE BF16 at the same cell."""
    cells = collections.defaultdict(list)
    oom = set()
    for r in rows:
        key = (r["rank"], r["micro"], r["mode"])
        if r["status"] == "OK":
            cells[key].append(r)
        else:
            oom.add(key)
    table = []
    for key in sorted(set(cells) | oom):
        rank, micro, mode = key
        c = cells.get(key, [])
        if not c:
            table.append({"rank": rank, "micro": micro, "mode": mode, "n": 0, "status": "OOM"})
            continue
        tp = [x["tokens_per_s"] for x in c]
        table.append({
            "rank": rank, "micro": micro, "mode": mode, "n": len(c), "status": "OK",
            "tokens_per_s": statistics.mean(tp), "tokens_per_s_sd": statistics.stdev(tp) if len(tp) > 1 else 0.0,
            "step_s": statistics.mean(x["step_s_median"] for x in c),
            "fwdbwd_s": statistics.mean(x["fwdbwd_s_median"] for x in c),
            "opt_s": statistics.mean(x["opt_s_median"] for x in c),
            "peak_alloc_GB": max(x["peak_alloc_GB"] for x in c),
            "peak_reserved_GB": max(x["peak_reserved_GB"] for x in c),
            "weights_GB": c[0]["weights_GB"],
            "skipped": sum(x["skipped_in_timed"] for x in c),
        })
    ref = {(t["rank"], t["micro"], t["mode"]): t.get("tokens_per_s") for t in table}
    for t in table:
        for name, m in (("vs_fp32", "fp32"), ("vs_bf16_te", "bf16_te")):
            base = ref.get((t["rank"], t["micro"], m))
            t[name] = t["tokens_per_s"] / base if t.get("tokens_per_s") and base else None
    return table


def write_summary(dirs, out: Path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from plot_pilots import COLORS, GRID, INK, INK2, LABELS, ORDER, SURFACE

    rows = load_rows(dirs)
    if not rows:
        raise SystemExit(f"no bench results in {dirs}")
    table = summarize(rows)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["rank", "micro", "mode", "n", "status", "tokens_per_s", "tokens_per_s_sd", "vs_fp32", "vs_bf16_te",
              "step_s", "fwdbwd_s", "opt_s", "peak_alloc_GB", "peak_reserved_GB", "weights_GB", "skipped"]
    with open(out / "x05_bench.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(table)
    with open(out / "x05_bench_raw.csv", "w", newline="") as f:
        keys = sorted({k for r in rows for k in r})
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)

    jobs = sorted({str(r["job"]) for r in rows})
    lines = ["# X05: isolated throughput and memory (Qwen2.5-1.5B + LoRA, WikiText-103, GH200)", "",
             f"Jobs {', '.join(jobs)}. One cell per GPU process, global batch 32 x 512, microbatch varied "
             "(accumulation = 32 / micro). Step time = median CUDA-synchronised wall time of one optimizer update "
             "(fwd+bwd over all microbatches, unscale, clip, AdamW); no logging syncs or eval in the timed region. "
             "Tokens/s mean over repeats (n). Memory = peak over warm-up + timed updates.", ""]
    for rank in sorted({t["rank"] for t in table}):
        lines += [f"## r = {rank}", "",
                  "| micro | mode | n | tokens/s | vs FP32 | vs TE BF16 | fwd+bwd (s) | optimizer (s) | peak alloc (GB) | skipped |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for t in sorted((t for t in table if t["rank"] == rank),
                        key=lambda t: (t["micro"], ORDER.index(t["mode"]) if t["mode"] in ORDER else 99)):
            if t["status"] != "OK":
                lines.append(f"| {t['micro']} | {LABELS.get(t['mode'], t['mode'])} | 0 | OOM | | | | | | |")
                continue
            f2 = lambda v: f"{v:.2f}x" if v else "-"  # noqa: E731
            lines.append(
                f"| {t['micro']} | {LABELS.get(t['mode'], t['mode'])} | {t['n']} | {t['tokens_per_s']:,.0f} "
                f"+- {t['tokens_per_s_sd']:,.0f} | {f2(t['vs_fp32'])} | {f2(t['vs_bf16_te'])} | {t['fwdbwd_s']:.3f} | "
                f"{t['opt_s']:.4f} | {t['peak_alloc_GB']:.1f} | {t['skipped']} |")
        lines.append("")
    (out / "x05_bench.md").write_text("\n".join(lines) + "\n")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ranks = sorted({t["rank"] for t in table})
    fig, axes = plt.subplots(1, len(ranks), figsize=(4.2 * len(ranks), 3.6), sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, rank in zip(axes[0], ranks):
        ax.set_facecolor(SURFACE)
        for mode in [m for m in ORDER if any(t["mode"] == m for t in table)]:
            pts = sorted((t["micro"], t["tokens_per_s"]) for t in table
                         if t["rank"] == rank and t["mode"] == mode and t["status"] == "OK")
            if pts:
                ax.plot(*zip(*pts), marker="o", color=COLORS[mode], label=LABELS.get(mode, mode), lw=2)
        ax.set_xscale("log", base=2)
        micros = sorted({t["micro"] for t in table})
        ax.set_xticks(micros, [str(m) for m in micros])
        ax.set_title(f"r = {rank}", color=INK, fontsize=10)
        ax.set_xlabel("microbatch (sequences)", color=INK2, fontsize=9)
        ax.grid(True, color=GRID, lw=0.6)
        ax.tick_params(colors=INK2, labelsize=8)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0][0].set_ylabel("training tokens / s (one GH200)", color=INK2, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("X05: training throughput by precision mode and microbatch", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(out / "x05_bench.png", dpi=150, facecolor=SURFACE)
    print("\n".join(lines))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--summarize", nargs="+", metavar="DIR", help="summarise bench dirs instead of benchmarking")
    p.add_argument("--summary-out", default=None, help="default: the first --summarize dir")
    p.add_argument("--mode", choices=["fp32", "bf16", "fp16", "bf16_te", "fp8_te"])
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--targets", default="q_proj,v_proj")
    p.add_argument("--micros", default="8 16 32")
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--timed", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--max-train-tokens", type=int, default=20_000_000)
    p.add_argument("--rep", type=int, default=0, help="repeat index (file name); set by the launcher")
    p.add_argument("--out")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    if a.summarize:
        write_summary(a.summarize, Path(a.summary_out or a.summarize[0]))
        return 0
    if not (a.mode and a.out):
        raise SystemExit("--mode and --out are required to benchmark")
    return run_bench(a)


if __name__ == "__main__":
    sys.exit(main())

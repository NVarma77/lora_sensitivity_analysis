"""X07 analysis: amax-history intervention vs control, per docs/X07_intervention_plan.md.

Usage: python scripts/x07_analysis.py [--out results/x07_summary]

Loss part (as pre-registered): for seeds 1, 2 the final val loss of X07 arms (history 1, 1024) vs the
X01 fp8_te r16 control (history 16), D = arm - control, and the gap vs the X01 bf16_te r16 reference.

Mechanism part (DEVIATION from the plan, see X07_conclusion.md): the plan's staleness metric
s = |log2(scale_used / scale_from_current_amax)| needs the current amax, but TE zeroes
amax_history[0] when it rolls the history at the scale update, so `amax_latest` was logged as 0 in every
row. What was logged is exact enough to rebuild a proxy: with margin 0, scale = fmax / max(amax_history)
(checked: scale * amax_history_max == 448 / 57344 for every nonzero row). In the history-1 arm the scale
therefore encodes the most recent amax, so for the same seed, update, module and tensor:
    s_proxy = |log2(scale_amax1024 / scale_amax1)|
i.e. how far the 1024-window scale sits from the recent-amax scale. s(amax1) = 0 by construction, so the
decision rule's "median s differs by >= 0.25" becomes "median s_proxy(amax1024) >= 0.25". The two arms
are separate runs, so s_proxy also contains cross-run trajectory differences (biases it upward).
Rows where either arm has scale 1.0 (TE default, tensor never cast: output / grad_input) are dropped.
"""

import argparse
import csv
import math
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS = (1, 2)
X01 = {1: "results/x01_seed1/job-3715249", 2: "results/x01_seed2/job-3716333"}


def final_val(run_dir):
    rows = list(csv.DictReader(open(Path(run_dir) / "eval.csv")))
    return {int(r["successful_update"]): float(r["val_loss"]) for r in rows}


def x07_dir(arm, seed):
    hits = sorted((ROOT / "results/x07").glob("X07-%s-*-s%d-*" % (arm, seed)))
    assert len(hits) == 1, (arm, seed, hits)
    return hits[0]


def x01_dir(mode, seed):
    hits = sorted((ROOT / X01[seed]).glob("P2PILOT-*-r16-%s-s%d-*" % (mode, seed)))
    assert len(hits) == 1, (mode, seed, hits)
    return hits[0]


def scales(run_dir):
    out = {}
    for r in csv.DictReader(open(run_dir / "fp8_scaling.csv")):
        out[(int(r["update"]), r["module"], r["direction"], r["tensor"])] = float(r["scale"])
    return out


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = math.floor(k), math.ceil(k)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/x07_summary")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)

    rows, curves, s_by_update = [], {}, {}
    for seed in SEEDS:
        ctrl = final_val(x01_dir("fp8_te", seed))
        bf16 = final_val(x01_dir("bf16_te", seed))
        curves[(seed, "control16")] = ctrl
        curves[(seed, "bf16_te")] = bf16
        sc1 = scales(x07_dir("amax1", seed))
        sc1024 = scales(x07_dir("amax1024", seed))
        s = {}
        for k, v1024 in sc1024.items():
            v1 = sc1.get(k)
            if v1 is None or v1 == 1.0 or v1024 == 1.0 or k[0] < 100:
                continue
            s.setdefault(k[3], []).append(abs(math.log2(v1024 / v1)))
            s_by_update.setdefault((seed, k[0]), []).append(abs(math.log2(v1024 / v1)))
        s_all = [x for xs in s.values() for x in xs]
        for arm in ("amax1", "amax1024"):
            ev = final_val(x07_dir(arm, seed))
            curves[(seed, arm)] = ev
            last = max(ev)
            rows.append({
                "seed": seed, "arm": arm, "update": last,
                "val_loss": round(ev[last], 5), "control16": round(ctrl[last], 5),
                "bf16_te": round(bf16[last], 5),
                "D": round(ev[last] - ctrl[last], 5),
                "gap_vs_bf16": round(ev[last] - bf16[last], 5),
                "control_gap_vs_bf16": round(ctrl[last] - bf16[last], 5),
                "s_median": 0.0 if arm == "amax1" else round(statistics.median(s_all), 4),
                "s_p95": 0.0 if arm == "amax1" else round(pct(s_all, 0.95), 4),
                "s_input_median": "" if arm == "amax1" else round(statistics.median(s.get("input", [0])), 4),
                "s_grad_output_median": "" if arm == "amax1" else round(statistics.median(s.get("grad_output", [0])), 4),
                "s_weight_median": "" if arm == "amax1" else round(statistics.median(s.get("weight", [0])), 4),
                "s_nonweight_median_posthoc": "" if arm == "amax1" else round(statistics.median(
                    s.get("input", []) + s.get("grad_output", [])), 4),
                "n_s": len(s_all),
            })

    with open(out / "X07_control_vs_intervention.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # decision per the pre-registered rule
    loss_m2 = all(abs(r["D"]) < 0.002 and r["gap_vs_bf16"] >= 0.007 for r in rows)
    loss_m1 = all((r["D"] <= -0.002) if r["arm"] == "amax1" else (r["D"] >= 0.002) for r in rows)
    s_ok = all(r["s_median"] >= 0.25 for r in rows if r["arm"] == "amax1024")
    if loss_m2 and s_ok:
        verdict = "Supports M2 / contradicts M1"
    elif loss_m1 and s_ok:
        verdict = "Supports M1"
    elif loss_m2 and not s_ok:
        verdict = "Fails to distinguish (loss unmoved, but the arms barely changed the scales)"
    else:
        verdict = "Mixed or not reproducible"

    lines = ["# X07 result: amax history length (pre-registered in docs/X07_intervention_plan.md)", "",
             "| seed | arm | val loss | control (16) | D | gap vs TE BF16 | control gap | median s | p95 s |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| %d | %s | %.4f | %.4f | %+.4f | %+.4f | %+.4f | %s | %s |" % (
            r["seed"], r["arm"], r["val_loss"], r["control16"], r["D"], r["gap_vs_bf16"],
            r["control_gap_vs_bf16"], r["s_median"], r["s_p95"]))
    lines += ["", "Loss criterion M2 (|D| < 0.002 and gap >= 0.007, both seeds): **%s**" % loss_m2,
              "", "Loss criterion M1 (amax1 D <= -0.002, amax1024 D >= +0.002, both seeds): **%s**" % loss_m1,
              "", "Mechanism condition (median s_proxy of amax1024 >= 0.25, updates 100-800): **%s**" % s_ok,
              "", "**Decision (pre-registered rule): %s.**" % verdict,
              "", "Post-hoc, NOT pre-registered: frozen base weights have constant amax, so s = 0 for them by",
              "construction (1/3 of rows). Excluding weights (input + grad_output only), median s_proxy of amax1024 =",
              "%s. Per-tensor medians: input %s, grad_output %s, weight %s." % (
                  ", ".join("seed %d: %s" % (r["seed"], r["s_nonweight_median_posthoc"]) for r in rows if r["arm"] == "amax1024"),
                  "/".join(str(r["s_input_median"]) for r in rows if r["arm"] == "amax1024"),
                  "/".join(str(r["s_grad_output_median"]) for r in rows if r["arm"] == "amax1024"),
                  "/".join(str(r["s_weight_median"]) for r in rows if r["arm"] == "amax1024"))]
    (out / "X07_decision.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available; skipped X07_result.png")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"control16": "#4C72B0", "amax1": "#DD8452", "amax1024": "#55A868"}
    for seed, ls in zip(SEEDS, ("-", "--")):
        ref = curves[(seed, "bf16_te")]
        for arm, c in colors.items():
            ev = curves[(seed, arm)]
            us = sorted(u for u in ev if u in ref and u > 0)
            ax[0].plot(us, [ev[u] - ref[u] for u in us], ls, color=c,
                       label="%s, seed %d" % ({"control16": "history 16 (control)"}.get(arm, arm), seed))
        us = sorted(u for (sd, u) in s_by_update if sd == seed)
        ax[1].plot(us, [statistics.median(s_by_update[(seed, u)]) for u in us], ls, color="#55A868",
                   label="median, seed %d" % seed)
        ax[1].plot(us, [pct(s_by_update[(seed, u)], 0.95) for u in us], ls, color="#999999",
                   label="p95, seed %d" % seed)
    ax[0].axhline(0, color="k", lw=0.5)
    ax[0].set(xlabel="update", ylabel="val loss - TE BF16 (nats)", title="FP8 gap by amax history length")
    ax[0].legend(fontsize=7)
    ax[1].axhline(0.25, color="r", lw=0.8, ls=":", label="decision threshold 0.25")
    ax[1].set(xlabel="update", ylabel="|log2(scale_1024 / scale_1)|",
              title="Scale staleness proxy, history 1024 vs 1")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "X07_result.png", dpi=140)
    print("wrote", out / "X07_result.png")


if __name__ == "__main__":
    main()

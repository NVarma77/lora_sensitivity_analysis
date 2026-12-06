"""Build the central run ledger, the X01 manifest and the X01 interaction table (handbook §11 X01, §14.5).

Usage (repo root, light: only reads JSON/CSV):  python scripts/build_ledger.py

Reads every results/**/run.json (code_snapshot copies excluded) with its config.json and eval.csv and writes
  manifests/ledger.csv            one row per attempted run, handbook §14.5 columns (+ notes)
  manifests/X01_manifest.csv      one row per expected X01 cell x seed, with the run that fills it or MISSING
  manifests/X01_interaction.csv   per rank and seed: paired gaps D = val(mode) - val(reference)
  manifests/X01_interaction.md    mean +- sd over seeds of the gaps
The ledger is regenerated from the run directories (the run directories are the append-only record;
nothing is deleted from them), so historical failures stay in it as long as their run.json exists.
"""

import csv
import json
import subprocess
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _live_jobs():
    """Slurm job IDs still queued/running; None if squeue is unavailable (then RUNNING is left as is)."""
    try:
        out = subprocess.run(["squeue", "-h", "--me", "-o", "%i"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=30)
        return set(out.stdout.split()) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


LIVE_JOBS = _live_jobs()
OUT = ROOT / "manifests"

LEDGER_COLS = ["study_id", "condition_id", "owner", "seed", "protocol_version", "run_id", "date_started",
               "date_finished", "slurm_id", "gpu_type", "n_gpus", "status", "failure_type", "exact_config_path",
               "artifact_path", "code_sha", "dataset_sha", "mean_val_loss", "final_val_loss", "tokens_per_sec",
               "peak_hbm_bytes", "notes"]

# Core X01 matrix (task plan): 4 precisions x 3 ranks; TE BF16 is the backend-matched control (X02 arm B),
# run alongside every X01 cell so the FP8 gap can be read against the same TE backend.
X01_MODES = ["fp32", "bf16", "fp16", "fp8_te"]
X01_CONTROL = ["bf16_te"]
X01_RANKS = [8, 16, 32]
X01_SEEDS = [0, 1, 2, 3]  # plan: seed 0 = P1, 1 = P2, 2 = P3; seed 3 is an extra P2 seed
PLAN_OWNER = {0: "P1", 1: "P2", 2: "P3", 3: "P2 (extra)"}
X01_UPDATES = 800


def read_csv(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds") if t else ""


def study_of(path):
    s = str(path)
    if "/x01_seed" in s:
        return "X01"
    for key, sid in (("/smoke_phaseA", "SMOKE"), ("/x04_ckpt", "X04"), ("/x05_ddp", "X05"), ("/x06", "X06"),
                     ("/x07", "X07")):
        if key in s:
            return sid
    if "fp8_proof" in s:
        return "X02"
    return "X00"


def load(run_json):
    d = run_json.parent
    run = json.loads(run_json.read_text())
    cfg = json.loads((d / "config.json").read_text()) if (d / "config.json").exists() else {}
    ev = read_csv(d / "eval.csv") if (d / "eval.csv").exists() else []
    tr = read_csv(d / "train.csv") if (d / "train.csv").exists() else []
    env = run.get("environment", {})
    method, tng = cfg.get("method", {}), cfg.get("training", {})
    mode = cfg.get("precision", {}).get("mode", "")
    rank = method.get("rank")
    vals = [float(e["val_loss"]) for e in ev if int(e["successful_update"]) > 0]
    ok = [t for t in tr if t.get("optimizer_step_skipped") == "False" and int(t["successful_update"]) > 5]
    tps = statistics.median(float(t["loss_denominator"]) / float(t["step_seconds"]) for t in ok) if ok else None
    failure = run.get("failure")
    study = study_of(d)
    notes = []
    if "P2PILOT" in run.get("run_id", ""):
        notes.append("P2PILOT id prefix = X01 trainer (ADR-002 accepted)")
    status = run.get("status", "UNKNOWN")
    failure_type = (failure.get("type") if isinstance(failure, dict) else failure) or ""
    if status == "RUNNING" and LIVE_JOBS is not None and env.get("slurm_job_id", "") not in LIVE_JOBS:
        # process died without writing its final status (e.g. an exception); see the job's logs/
        status, failure_type = "FAILED_CRASH", "run.json still RUNNING after its job ended"
    if env.get("code_dirty"):
        notes.append("code dirty; diff in job code_snapshot/")
    if run.get("skipped_steps"):
        notes.append(f"{run['skipped_steps']} skipped steps")
    return {
        "study_id": study,
        "condition_id": f"{study}-r{rank}-{mode}" + (f"-{method.get('name')}" if method.get("name") not in (None, "lora") else ""),
        "owner": "P2",  # every run on disk so far was executed by P2's account
        "seed": tng.get("seed", ""),
        "protocol_version": "v1",
        "run_id": run.get("run_id", d.name),
        "date_started": iso(run.get("started")),
        "date_finished": iso(run.get("finished")),
        "slurm_id": env.get("slurm_job_id", ""),
        "gpu_type": env.get("device", ""),
        "n_gpus": int(run.get("world_size") or cfg.get("distributed", {}).get("world_size") or 1),
        "status": status,
        "failure_type": failure_type,
        "exact_config_path": str((d / "config.json").relative_to(ROOT)),
        "artifact_path": str(d.relative_to(ROOT)),
        "code_sha": env.get("code_sha", ""),
        "dataset_sha": run.get("data", {}).get("train_sha256", ""),
        "mean_val_loss": f"{statistics.mean(vals):.6f}" if vals else "",
        "final_val_loss": f"{vals[-1]:.6f}" if vals else "",
        "tokens_per_sec": f"{tps:.1f}" if tps else "",
        "peak_hbm_bytes": run.get("peak_allocated_bytes", ""),
        "notes": "; ".join(notes),
        # internal fields (not written to the ledger)
        "_mode": mode, "_rank": rank, "_updates": tng.get("updates"), "_final": vals[-1] if vals else None,
    }


def main():
    runs = sorted((load(p) for p in ROOT.glob("results/**/run.json") if "code_snapshot" not in p.parts),
                  key=lambda r: (r["study_id"], r["date_started"], r["run_id"]))
    OUT.mkdir(exist_ok=True)
    with open(OUT / "ledger.csv", "w", newline="") as f:
        w = csv.DictWriter(f, LEDGER_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(runs)

    # X01 manifest: latest COMPLETED run at the frozen update budget fills each cell; duplicates are flagged.
    x01 = [r for r in runs if r["study_id"] == "X01" and r["_updates"] == X01_UPDATES]
    by_cell = defaultdict(list)
    for r in x01:
        by_cell[(r["_mode"], r["_rank"], r["seed"])].append(r)
    rows, filled = [], {}
    for seed in X01_SEEDS:
        for rank in X01_RANKS:
            for mode in X01_MODES + X01_CONTROL:
                cands = by_cell.get((mode, rank, seed), [])
                done = [c for c in cands if c["status"] == "COMPLETED"]
                pick = done[-1] if done else (cands[-1] if cands else None)
                if pick and pick["status"] == "COMPLETED":
                    filled[(mode, rank, seed)] = pick["_final"]
                rows.append({"cell_id": f"X01-r{rank}-{mode}-s{seed}", "rank": rank, "mode": mode,
                             "role": "core" if mode in X01_MODES else "TE BF16 control",
                             "seed": seed, "plan_owner": PLAN_OWNER[seed],
                             "status": pick["status"] if pick else "MISSING",
                             "attempts": len(cands), "run_id": pick["run_id"] if pick else "",
                             "artifact_path": pick["artifact_path"] if pick else "",
                             "final_val_loss": pick["final_val_loss"] if pick else ""})
    with open(OUT / "X01_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # Sanity (T15): unique cell IDs, no cell silently filled twice.
    ids = [r["cell_id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate X01 cell IDs"
    dups = {k: len(v) for k, v in by_cell.items() if len([c for c in v if c["status"] == "COMPLETED"]) > 1}

    # Paired interaction gaps (handbook: D(r, FP8) = val(r, FP8) - val(r, BF16), compared across r).
    gaps = [("fp8_te", "bf16"), ("fp8_te", "bf16_te"), ("bf16_te", "bf16"), ("bf16", "fp32"),
            ("fp16", "fp32"), ("fp8_te", "fp32")]
    irows = []
    for rank in X01_RANKS:
        for seed in X01_SEEDS:
            for a, b in gaps:
                if (a, rank, seed) in filled and (b, rank, seed) in filled:
                    irows.append({"rank": rank, "seed": seed, "gap": f"{a} - {b}",
                                  "val_a": f"{filled[(a, rank, seed)]:.6f}", "val_b": f"{filled[(b, rank, seed)]:.6f}",
                                  "D": f"{filled[(a, rank, seed)] - filled[(b, rank, seed)]:+.6f}"})
    with open(OUT / "X01_interaction.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["rank", "seed", "gap", "val_a", "val_b", "D"])
        w.writeheader()
        w.writerows(irows)

    lines = ["# X01 paired gaps (mean ± sample sd over seeds, nats of val loss)", "",
             "Generated by scripts/build_ledger.py from manifests/X01_interaction.csv. "
             "Same seed = same data order and LoRA init, so gaps are paired within seed.", "",
             "| gap | " + " | ".join(f"r={r}" for r in X01_RANKS) + " |", "|---|" + "---|" * len(X01_RANKS)]
    for a, b in gaps:
        cells = []
        for rank in X01_RANKS:
            ds = [float(r["D"]) for r in irows if r["rank"] == rank and r["gap"] == f"{a} - {b}"]
            cells.append("-" if not ds else (f"{ds[0]:+.4f} (n=1)" if len(ds) == 1 else
                         f"{statistics.mean(ds):+.4f} ± {statistics.stdev(ds):.4f} (n={len(ds)})"))
        lines.append(f"| {a} − {b} | " + " | ".join(cells) + " |")
    (OUT / "X01_interaction.md").write_text("\n".join(lines) + "\n")

    n_core = sum(1 for r in rows if r["role"] == "core")
    n_core_done = sum(1 for r in rows if r["role"] == "core" and r["status"] == "COMPLETED")
    print(f"ledger: {len(runs)} runs -> manifests/ledger.csv")
    print(f"X01 core cells filled: {n_core_done}/{n_core} (seeds {X01_SEEDS}); "
          f"missing: {sorted({r['seed'] for r in rows if r['status'] == 'MISSING'})}")
    print(f"cells with >1 completed attempt: {dups or 'none'}")
    print((OUT / "X01_interaction.md").read_text())


if __name__ == "__main__":
    main()

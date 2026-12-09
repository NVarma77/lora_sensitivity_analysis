"""Assemble release/ per handbook §22.4 from the repo and archived results. CSV/file work only, no GPU.

Usage: python scripts/build_release.py   (re-run after new results; it rebuilds release/ from scratch,
       except files under release/checks/ and release/paper|slides/ that a person wrote, which are kept)

Layout written:
  paper/      report markdown (+ PDF if present at docs/report/*.pdf)
  slides/     README pointing to the deck (exported PDF dropped here by hand)
  code/       README.md, requirements.lock, configs/, src/, tests/, scripts/
  manifests/  protocol_v1.yaml, ledger.csv, X01_manifest.csv, X01_interaction.csv/.md
  data/       dataset_hashes.json
  results/    raw_run_logs_index.csv, aggregate_core.csv, figures/, precision_coverage/, profiler_trace_index.csv,
              study summaries (x03/x04/x06/x07 summary dirs, x05 bench + ddp md/csv)
  checks/     reproduction_passed.md, contribution_statement.md, known_limitations.md (templates if missing)
"""

import csv
import hashlib
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REL = ROOT / "release"
KEEP = ("checks", "paper", "slides")


def cp(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__", "*.pt", "ckpt"))
    else:
        shutil.copy2(src, dst)
    return True


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    REL.mkdir(exist_ok=True)
    for d in REL.iterdir():
        if d.name not in KEEP:
            shutil.rmtree(d) if d.is_dir() else d.unlink()

    # paper / slides
    for f in (ROOT / "docs/report").glob("*"):
        if f.suffix in (".md", ".pdf", ".csv"):
            cp(f, REL / "paper" / f.name)
    s = REL / "slides/README.md"
    if not s.exists():
        s.parent.mkdir(parents=True, exist_ok=True)
        s.write_text("# Slides\n\nDeck: Claude artifact \"LoRA precision sensitivity: results\" "
                     "(https://claude.ai/artifact/P7SvmtyxhFpJuWyGmg5D6F). Export it to PDF as "
                     "`DipDesk_Final_Talk.pdf` and place it here.\n")

    # code
    for sub in ("src", "tests", "configs", "scripts"):
        cp(ROOT / sub, REL / "code" / sub)
    cp(ROOT / "pyproject.toml", REL / "code/pyproject.toml")
    cp(ROOT / "docs/precision.md", REL / "code/docs/precision.md")
    cp(ROOT / "decisions", REL / "code/docs/decisions")
    env = sorted(ROOT.glob("results/x01_seed1/job-*/environment.txt"))[-1]
    txt = env.read_text()
    freeze = txt.split("## pip freeze", 1)[1] if "## pip freeze" in txt else txt
    (REL / "code/requirements.lock").write_text(
        f"# pip freeze of the job environment ({env.relative_to(ROOT)}); platform linux-aarch64, GH200, CUDA 12.9.\n"
        "# Transformer Engine 2.20.2 is built from source (wheel in wheels/); see code/README.md.\n"
        + freeze.strip() + "\n")
    cp(ROOT / "docs/release_code_README.md", REL / "code/README.md")

    # manifests
    for f in ("protocol_v1.yaml", "ledger.csv", "X01_manifest.csv", "X01_interaction.csv", "X01_interaction.md"):
        cp(ROOT / "manifests" / f, REL / "manifests" / f)

    # data hashes from every run.json (they must agree)
    keys = {}
    for rj in ROOT.glob("results/**/run.json"):
        if "code_snapshot" in rj.parts:
            continue
        try:
            d = json.loads(rj.read_text()).get("data")
        except Exception:
            continue
        if d and "key" in d:
            keys.setdefault(d["key"], {**d, "n_runs": 0})["n_runs"] += 1
    (REL / "data").mkdir(exist_ok=True)
    (REL / "data/dataset_hashes.json").write_text(json.dumps(
        {"dataset": "Salesforce/wikitext wikitext-103-raw-v1 @ b08601e04326c79dfdd32d625aee71d232d685c3",
         "tokenizer": "Qwen/Qwen2.5-1.5B @ 8faed761d45a263340a0528343f099c05c9a4323",
         "tokenized_bundles": keys}, indent=2) + "\n")

    # raw run index
    rows = []
    for rj in sorted(ROOT.glob("results/**/run.json")):
        if "code_snapshot" in rj.parts:
            continue
        d = rj.parent
        try:
            r = json.loads(rj.read_text())
        except Exception:
            continue
        cfgp = d / "config.json"
        cfg = json.loads(cfgp.read_text()) if cfgp.exists() else {}
        m = re.search(r"job-(\d+)", str(d))
        rows.append({"run_id": r.get("run_id", d.name), "path": str(d.relative_to(ROOT)), "status": r.get("status"),
                     "slurm_job": (m.group(1) if m else (r.get("environment") or {}).get("slurm_job_id", "")),
                     "mode": (cfg.get("precision") or {}).get("mode", ""), "rank": (cfg.get("method") or {}).get("rank", ""),
                     "seed": (cfg.get("training") or {}).get("seed", ""),
                     "successful_updates": r.get("successful_updates"), "skipped_steps": r.get("skipped_steps"),
                     "files": ";".join(sorted(p.name for p in d.iterdir() if p.is_file()))})
    (REL / "results").mkdir(exist_ok=True)
    with open(REL / "results/raw_run_logs_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # aggregate core = X01 manifest joined with paired gaps
    cp(ROOT / "manifests/X01_manifest.csv", REL / "results/aggregate_core.csv")
    cp(ROOT / "manifests/X01_interaction.csv", REL / "results/aggregate_core_paired_gaps.csv")

    # figures F1-F9
    fig = REL / "results/figures"
    for f in (ROOT / "results/figures").glob("F*"):
        cp(f, fig / f.name)
    extra = {"F5_x05_scaling.png": [ROOT / "results/x05_ddp/job-3738748/x05_ddp.png"],
             "F6_fp8_error_by_layer.png": [ROOT / "results/x04_summary/X04_diagnostic_plots/fp8_error_by_layer.png"],
             "F7a_fp16_scaler.png": [ROOT / "results/x04_summary/X04_diagnostic_plots/fp16_scaler.png"],
             "F7b_fp8_amax_training.png": [ROOT / "results/x04_summary/X04_diagnostic_plots/fp8_amax_training.png"],
             "F7c_fp8_range_by_layer.png": [ROOT / "results/x04_summary/X04_diagnostic_plots/fp8_range_by_layer.png"],
             "F8_x03_rank_mechanism.png": [ROOT / "results/x03_summary/X03_rank_mechanism.png"],
             "F9_x06_method_comparison.png": [ROOT / "results/x06_summary/X06_method_comparison.png"],
             "X07_result.png": [ROOT / "results/x07_summary/X07_result.png"],
             "X02_fp8_profiler_evidence.png": [ROOT / "results/p2_midterm/proof-3497550/fp8_proof/fp8_profiler_evidence.png"]}
    missing = []
    for name, cands in extra.items():
        cands = [c for c in cands if c.exists()]
        if cands:
            cp(cands[-1], fig / name)
        else:
            missing.append(name)

    # study summaries
    for sub in ("x03_summary", "x04_summary", "x06_summary", "x07_summary", "x01_summary"):
        cp(ROOT / "results" / sub, REL / "results" / sub)
    for p in ROOT.glob("results/x05/job-*/x05_bench.*"):
        cp(p, REL / "results/x05_bench" / p.name)
    for p in ROOT.glob("results/x05_ddp/job-3738748/x05_ddp.*"):  # 3727459 failed (bare torchrun), not released
        cp(p, REL / "results/x05_ddp" / p.name)

    # precision coverage: one run per mode
    pc = REL / "results/precision_coverage"
    for mode in ("fp32", "bf16", "fp16", "bf16_te", "fp8_te"):
        hits = sorted(ROOT.glob(f"results/x01_seed1/job-3715249/*-r16-{mode}-s1-*"))
        if hits:
            for f in ("precision.json", "coverage.json", "param_audit.json"):
                cp(hits[0] / f, pc / mode / f)

    # profiler trace index
    tr = []
    for p in sorted(ROOT.glob("results/**/*")):
        if "code_snapshot" in p.parts or not p.is_file():
            continue
        if p.suffix == ".nsys-rep" or "kern" in p.name or p.name.endswith("trace.json"):
            tr.append({"path": str(p.relative_to(ROOT)), "bytes": p.stat().st_size, "sha256": sha(p)})
    with open(REL / "results/profiler_trace_index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["path", "bytes", "sha256"])
        w.writeheader()
        w.writerows(tr)

    # checks templates
    ck = REL / "checks"
    ck.mkdir(exist_ok=True)
    tmpl = {
        "reproduction_passed.md": "# Reproduction check\n\nSTATUS: NOT YET RUN.\n\nProcedure (handbook §22.4 sign-off): a teammate other "
        "than the owner clones the repo at the release commit, follows code/README.md, runs one small run "
        "(`scripts/repro_check.sbatch`), and regenerates every published figure from archived results. Record "
        "date, person, job id, commit and outcome here.\n",
        "contribution_statement.md": "# Contribution statement\n\nTO BE AGREED BY ALL THREE MEMBERS (handbook §22.3). Fill in per person: "
        "conception/design, implementation, experiment execution, analysis, writing, critical revision, final approval.\n\n"
        "| member | conception | implementation | execution | analysis | writing | revision | approval |\n|---|---|---|---|---|---|---|---|\n"
        "| Person 1 | | | | | | | |\n| Person 2 | | | | | | | |\n| Person 3 | | | | | | | |\n",
    }
    for name, body in tmpl.items():
        if not (ck / name).exists():
            (ck / name).write_text(body)
    lim = ROOT / "docs/report/DipDesk_Precision_LoRA.md"
    if lim.exists():
        t = lim.read_text()
        sec = t.split("## 6. Limitations", 1)[1].split("\n## ", 1)[0] if "## 6. Limitations" in t else ""
        (ck / "known_limitations.md").write_text("# Known limitations\n\n(Copied from the report §6 by scripts/build_release.py.)\n" + sec)
    print(f"release/ built: {len(rows)} runs indexed, {len(tr)} profiler files, missing figures: {missing or 'none'}")


if __name__ == "__main__":
    main()

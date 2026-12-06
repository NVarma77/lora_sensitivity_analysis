#!/usr/bin/env python
"""
DipDesk Person-1 one-shot pilot (single GPU, A100-friendly).

Qwen2.5-1.5B + LoRA (r = 8/16/32, alpha = r, targets q_proj/v_proj) on WikiText-103,
under FP32 / BF16 (autocast) / FP16 (autocast + GradScaler).
FP8 is NOT run here: it needs Transformer Engine on GH200 (DeltaAI). The heatmap marks it "not run".

Usage
  # 1) once, on a node WITH internet (login node / JupyterHub terminal):
  export HF_HOME=$SCRATCH/hf
  python dipdesk_p1_pilot.py --prepare_only --steps 100
  # 2) smoke test on a GPU node (~2-3 min):
  python dipdesk_p1_pilot.py --steps 5 --eval_every 5 --ranks 8 --precisions bf16 --out runs_smoke
  # 3) real run (completed runs are skipped on re-launch):
  python dipdesk_p1_pilot.py --steps 100
  # 4) re-make figures only:
  python dipdesk_p1_pilot.py --plot_only
"""
import argparse, contextlib, csv, gc, json, math, statistics, sys, time, traceback
from pathlib import Path

import torch
import torch.nn.functional as F


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs")
    p.add_argument("--model_id", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--steps", type=int, default=100, help="successful optimizer updates per run")
    p.add_argument("--ranks", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--precisions", nargs="+", default=["bf16", "fp16", "fp32"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--global_batch", type=int, default=32)
    p.add_argument("--micro_batch", type=int, default=4, help="lower to 2 if OOM")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--eval_every", type=int, default=25)
    p.add_argument("--val_blocks", type=int, default=64, help="fixed validation blocks of seq_len tokens")
    p.add_argument("--prepare_only", action="store_true")
    p.add_argument("--plot_only", action="store_true")
    return p.parse_args()


# ----------------------------------------------------------------------------- data
def build_data(args, tok):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / f"tokcache_L{args.seq_len}.pt"
    need_train = int(args.steps * args.global_batch * 1.25) + args.global_batch
    if cache.exists():
        c = torch.load(cache)
        if len(c["train"]) >= need_train and len(c["val"]) >= args.val_blocks:
            return c["train"], c["val"][: args.val_blocks]
    from datasets import load_dataset

    def to_blocks(ds, n_blocks):
        need = n_blocks * args.seq_len
        ids, i, B = [], 0, 1000
        while len(ids) < need and i < len(ds):
            texts = [t for t in ds[i : i + B]["text"] if t.strip()]
            i += B
            for e in tok(texts, add_special_tokens=False)["input_ids"]:
                ids.extend(e)
        n = len(ids) // args.seq_len
        assert n >= n_blocks, f"only {n} blocks available, need {n_blocks}"
        return torch.tensor(ids[: n_blocks * args.seq_len]).view(n_blocks, args.seq_len)

    tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    train_blocks = to_blocks(tr, need_train)
    val_blocks = to_blocks(va, args.val_blocks)
    torch.save({"train": train_blocks, "val": val_blocks}, cache)
    return train_blocks, val_blocks


# ----------------------------------------------------------------------------- helpers
def make_ctx(prec):
    if prec == "bf16":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if prec == "fp16":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


def loss_sum(model, ids, prec):
    """Sum of next-token NLL (natural log), computed in FP32. Labels = ids shifted by one."""
    with make_ctx(prec):
        logits = model(input_ids=ids, use_cache=False).logits
    logits = logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1), reduction="sum")


@torch.no_grad()
def evaluate(model, val_blocks, prec, seq_len):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val_blocks), 4):
        ids = val_blocks[i : i + 4].cuda(non_blocking=True)
        tot += loss_sum(model, ids, prec).item()
        n += ids.size(0) * (seq_len - 1)
    model.train()
    return tot / n, n


def lr_at(u, total, base):
    warm = max(1, int(0.05 * total))
    if u < warm:
        return base * (u + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, total - warm)))


# ----------------------------------------------------------------------------- one run
def _train(args, d, train_blocks, val_blocks, rank, prec):
    from transformers import AutoModelForCausalLM
    from peft import LoraConfig, get_peft_model

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.cuda.reset_peak_memory_stats()

    # FP32 master weights for every policy; autocast does the low-precision math.
    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=torch.float32, attn_implementation="sdpa").cuda()
    model.config.use_cache = False
    cfg = LoraConfig(task_type="CAUSAL_LM", r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
                     target_modules=["q_proj", "v_proj"])
    torch.manual_seed(args.seed)  # same seed before adapter init
    model = get_peft_model(model, cfg)
    model.train()

    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n, _ in trainable), "non-LoRA parameter is trainable!"
    assert all(p.abs().max().item() == 0 for n, p in trainable if "lora_B" in n), "lora_B should start at zero"
    n_trainable = sum(p.numel() for _, p in trainable)
    params = [p for _, p in trainable]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda") if prec == "fp16" else None

    L, GB, MB = args.seq_len, args.global_batch, args.micro_batch
    accum = GB // MB
    assert GB % MB == 0
    n_tok = GB * (L - 1)  # valid target tokens per global batch (constant, no padding)
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(train_blocks), generator=g)

    tf = open(d / "train.csv", "w", newline="")
    tw = csv.DictWriter(tf, ["attempted_step", "successful_update", "tokens_processed", "loss", "lr", "grad_norm",
                             "scale_before", "scale_after", "optimizer_step_skipped", "step_seconds", "allocated_bytes"])
    tw.writeheader()
    ef = open(d / "eval.csv", "w", newline="")
    ew = csv.DictWriter(ef, ["successful_update", "tokens_processed", "val_loss", "val_tokens", "perplexity"])
    ew.writeheader()

    def do_eval(u, tokens):
        vl, vn = evaluate(model, val_blocks, prec, L)
        ew.writerow(dict(successful_update=u, tokens_processed=tokens, val_loss=vl, val_tokens=vn, perplexity=math.exp(vl)))
        ef.flush()
        print(f"   eval u={u:4d} val_loss={vl:.5f}", flush=True)
        return vl

    init_val = do_eval(0, 0)
    last_val = init_val
    u = attempted = skipped = 0
    max_attempts = 2 * args.steps
    step_secs, status, failure = [], "COMPLETED", None

    while u < args.steps and attempted < max_attempts:
        idx = perm[(torch.arange(GB) + attempted * GB) % len(train_blocks)]
        batch = train_blocks[idx].cuda(non_blocking=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        tot = torch.zeros((), device="cuda")
        for m in range(accum):
            ls = loss_sum(model, batch[m * MB : (m + 1) * MB], prec)
            l = ls / n_tok  # token-weighted: constant global denominator
            (scaler.scale(l) if scaler else l).backward()
            tot += ls.detach()
        if scaler:
            scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        finite = bool(torch.isfinite(gn))
        loss_val = tot.item() / n_tok
        sb = scaler.get_scale() if scaler else None
        for grp in opt.param_groups:
            grp["lr"] = lr_at(u, args.steps, args.lr)
        if scaler:
            scaler.step(opt)  # skips internally if grads non-finite
            scaler.update()
        elif finite:
            opt.step()
        sa = scaler.get_scale() if scaler else None
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        attempted += 1
        did_skip = not finite
        if not did_skip:
            u += 1
        else:
            skipped += 1
        step_secs.append(dt)
        tw.writerow(dict(attempted_step=attempted, successful_update=u, tokens_processed=attempted * n_tok, loss=loss_val,
                         lr=opt.param_groups[0]["lr"], grad_norm=float(gn), scale_before=sb, scale_after=sa,
                         optimizer_step_skipped=int(did_skip), step_seconds=dt,
                         allocated_bytes=torch.cuda.memory_allocated()))
        tf.flush()
        if attempted % 10 == 0 or attempted == 1:
            print(f"   step {attempted:4d} upd={u:4d} loss={loss_val:.4f} gn={float(gn):.3f} {dt:.2f}s skipped={skipped}", flush=True)
        if did_skip and prec in ("fp32", "bf16"):
            status, failure = "FAILED_NUMERICAL", f"non-finite grad at attempt {attempted}"
            break
        if not did_skip and (u % args.eval_every == 0 or u == args.steps):
            last_val = do_eval(u, attempted * n_tok)
    if status == "COMPLETED" and u < args.steps:
        status, failure = "FAILED_NUMERICAL", f"only {u}/{args.steps} successful updates in {attempted} attempts"
    tf.close()
    ef.close()
    warm = step_secs[3:] if len(step_secs) > 6 else step_secs
    med = statistics.median(warm) if warm else float("nan")
    import transformers, peft
    return dict(status=status, failure=failure, trainable_params=n_trainable, successful_updates=u,
                attempted_steps=attempted, skipped_steps=skipped, init_val_loss=init_val,
                final_val_loss=last_val if status == "COMPLETED" else None,
                median_step_seconds=med, tokens_per_sec=n_tok / med if med == med else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                versions=dict(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__))


def run_one(args, train_blocks, val_blocks, rank, prec):
    run_id = f"qwen15b-wt103-r{rank}-{prec}-s{args.seed}-g1"
    d = Path(args.out) / run_id
    rj = d / "run.json"
    if rj.exists() and json.load(open(rj)).get("status") == "COMPLETED":
        print(f"[skip] {run_id} already completed")
        return
    d.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {run_id} ===", flush=True)
    meta = dict(run_id=run_id, precision=prec, rank=rank, alpha=rank, seed=args.seed, n_gpus=1,
                gpu=torch.cuda.get_device_name(0), steps_budget=args.steps, seq_len=args.seq_len,
                global_batch=args.global_batch, micro_batch=args.micro_batch, lr=args.lr,
                target_modules=["q_proj", "v_proj"], val_blocks=args.val_blocks,
                tf32_matmul=False, base_model=args.model_id, dataset="Salesforce/wikitext wikitext-103-raw-v1")
    t0 = time.time()
    try:
        meta.update(_train(args, d, train_blocks, val_blocks, rank, prec))
    except torch.cuda.OutOfMemoryError as e:
        meta.update(status="FAILED_OOM", failure=str(e)[:300])
    except Exception as e:
        traceback.print_exc()
        meta.update(status="FAILED_INFRA", failure=repr(e)[:300])
    meta["wall_seconds"] = time.time() - t0
    json.dump(meta, open(rj, "w"), indent=2)
    print(f"   -> {meta['status']}  final_val={meta.get('final_val_loss')}  tok/s={meta.get('tokens_per_sec')}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- plots
def make_plots(out):
    import numpy as np
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    runs = []
    for rj in sorted(out.glob("*/run.json")):
        r = json.load(open(rj))
        ef = rj.parent / "eval.csv"
        ev = list(csv.DictReader(open(ef))) if ef.exists() else []
        runs.append((r, ev))
    if not runs:
        print("no runs found")
        return
    cols = ["fp32", "bf16", "fp16", "fp8"]
    ranks = sorted({r["rank"] for r, _ in runs} | {8, 16, 32})
    color = {"fp32": "tab:blue", "bf16": "tab:green", "fp16": "tab:orange", "fp8": "tab:red"}

    # summary table
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "status", "precision", "rank", "seed", "trainable_params", "init_val_loss", "final_val_loss",
                    "skipped_steps", "tokens_per_sec", "peak_alloc_GB", "failure"])
        for r, _ in runs:
            pa = r.get("peak_allocated_bytes")
            w.writerow([r["run_id"], r["status"], r["precision"], r["rank"], r["seed"], r.get("trainable_params"),
                        r.get("init_val_loss"), r.get("final_val_loss"), r.get("skipped_steps"), r.get("tokens_per_sec"),
                        None if pa is None else round(pa / 2**30, 2), r.get("failure")])

    # fig1: validation curves per rank
    fig, axs = plt.subplots(1, len(ranks), figsize=(4.6 * len(ranks), 3.8), sharey=True)
    for ax, rk in zip(np.atleast_1d(axs), ranks):
        for r, ev in runs:
            if r["rank"] == rk and ev:
                ax.plot([int(e["successful_update"]) for e in ev], [float(e["val_loss"]) for e in ev], marker="o", ms=3,
                        color=color[r["precision"]], label=r["precision"].upper())
        ax.set_title(f"LoRA rank {rk}")
        ax.set_xlabel("successful optimizer updates")
        ax.grid(alpha=0.3)
        ax.legend()
    np.atleast_1d(axs)[0].set_ylabel("validation loss (nats/token)")
    fig.tight_layout()
    fig.savefig(out / "fig1_val_curves.png", dpi=200)
    plt.close(fig)

    # fig2: heatmap
    M = np.full((len(ranks), len(cols)), np.nan)
    st = {}
    for r, _ in runs:
        i, j = ranks.index(r["rank"]), cols.index(r["precision"])
        st[(i, j)] = r["status"]
        if r["status"] == "COMPLETED" and r.get("final_val_loss") is not None:
            M[i, j] = r["final_val_loss"]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.imshow(np.ma.masked_invalid(M), cmap="viridis_r", aspect="auto")
    ax.set_xticks(range(len(cols)), [c.upper() for c in cols])
    ax.set_yticks(range(len(ranks)), [f"r={rk}" for rk in ranks])
    for i in range(len(ranks)):
        for j in range(len(cols)):
            if not np.isnan(M[i, j]):
                t = f"{M[i, j]:.4f}"
            elif cols[j] == "fp8":
                t = "not run\n(needs GH200)"
            else:
                t = st.get((i, j), "not run").replace("FAILED_", "fail:\n")
            ax.text(j, i, t, ha="center", va="center", fontsize=8, color="white" if not np.isnan(M[i, j]) else "black")
    ax.set_title("Final validation loss (seed 0, short budget)")
    fig.tight_layout()
    fig.savefig(out / "fig2_heatmap.png", dpi=200)
    plt.close(fig)

    # fig3: delta vs BF16
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    b = cols.index("bf16")
    for p in ("fp32", "fp16"):
        j = cols.index(p)
        xs = [rk for k, rk in enumerate(ranks) if not np.isnan(M[k, j]) and not np.isnan(M[k, b])]
        ys = [M[k, j] - M[k, b] for k, rk in enumerate(ranks) if rk in xs]
        if xs:
            ax.plot(xs, ys, marker="o", color=color[p], label=f"{p.upper()} - BF16")
    ax.axhline(0, color="gray", lw=1)
    ax.set_xticks(ranks)
    ax.set_xlabel("LoRA rank")
    ax.set_ylabel("final val loss difference vs BF16")
    ax.set_title("Precision effect vs rank (1 seed: descriptive only)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "fig3_delta_vs_bf16.png", dpi=200)
    plt.close(fig)

    # fig4: throughput + memory
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    wdt = 0.25
    for k, p in enumerate(["fp32", "bf16", "fp16"]):
        tps = [next((r.get("tokens_per_sec") or 0 for r, _ in runs if r["rank"] == rk and r["precision"] == p), 0) for rk in ranks]
        mem = [next(((r.get("peak_allocated_bytes") or 0) / 2**30 for r, _ in runs if r["rank"] == rk and r["precision"] == p), 0) for rk in ranks]
        xs = np.arange(len(ranks)) + (k - 1) * wdt
        axs[0].bar(xs, tps, wdt, color=color[p], label=p.upper())
        axs[1].bar(xs, mem, wdt, color=color[p], label=p.upper())
    for a, t in zip(axs, ["tokens / s (steady state)", "peak allocated memory (GB)"]):
        a.set_xticks(range(len(ranks)), [f"r={rk}" for rk in ranks])
        a.set_title(t)
        a.grid(alpha=0.3, axis="y")
    axs[0].legend()
    fig.tight_layout()
    fig.savefig(out / "fig4_speed_memory.png", dpi=200)
    plt.close(fig)
    print(f"figures + summary.csv written to {out}/")


# ----------------------------------------------------------------------------- main
def main():
    args = get_args()
    if args.plot_only:
        make_plots(args.out)
        return
    bad = [p for p in args.precisions if p not in ("fp32", "bf16", "fp16")]
    if bad:
        sys.exit(f"{bad} not supported here (FP8 needs Transformer Engine on GH200/DeltaAI).")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_id)
    train_blocks, val_blocks = build_data(args, tok)
    print(f"train blocks={len(train_blocks)} val blocks={len(val_blocks)} seq_len={args.seq_len}")
    if args.prepare_only:
        from huggingface_hub import snapshot_download

        snapshot_download(args.model_id)
        print("data + model cached. Now run on a GPU node.")
        return
    assert torch.cuda.is_available(), "no GPU visible"
    for prec in args.precisions:  # precision outer loop: fast policies finish first
        for rank in args.ranks:
            run_one(args, train_blocks, val_blocks, rank, prec)
            make_plots(args.out)  # refresh figures after every run


if __name__ == "__main__":
    main()

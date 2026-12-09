"""DipDesk trainer: Qwen2.5-1.5B + LoRA (or full fine-tuning) under five precision policies.

Started as P2's stand-in pilot runner for the midterm (Oct 31 2026, ADR-001). Since ADR-002
(accepted 2026-12-05, signed off by P1/P3) it is the trainer for X01 (seeds 0-3, r8/16/32) and
X03-X07. The defaults --study "P2-pilot ..." and --run-prefix P2PILOT are kept unchanged so that
run names and config.json stay comparable with the archived runs; they do not mean a run is unofficial.
Added since the midterm: checkpoints (--save-at), FP8 telemetry and recipe flags (X07),
--method full (X06), and DDP via `python -m torch.distributed.run` (X05).

Follows the handbook where it is cheap to do so: §4.1 proposed protocol (Qwen2.5-1.5B
base, WikiText-103 raw v1, seq 512, LoRA q_proj/v_proj alpha=r dropout 0, AdamW lr 2e-4,
5% warmup + cosine, global batch 32, clip 1.0), §5.4 CSV fields, §12.1 token-sum loss.
Deviations, all recorded in config.json: training data is a deterministic article-ordered
prefix of the train split (max_train_tokens), validation is the first val_blocks blocks of
the validation split, microbatch 8 x accumulation 4 instead of 2 x 16.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fp8_backend  # noqa: E402
from precision import TE_MODES, build_precision_policy, record_as_row  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B"
MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
DATASET_ID = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
CACHE_DIR = Path(os.environ.get("DIPDESK_CACHE", "/work/nvme/bcrc/nvarma2/dipdesk_cache"))

TRAIN_FIELDS = [
    "attempted_step", "successful_update", "train_tokens_seen", "loss_numerator", "loss_denominator",
    "loss", "lr", "grad_norm", "scaler_value", "optimizer_step_skipped", "grad_finite",
    "scale_before", "scale_after", "step_seconds", "allocated_bytes",
]
EVAL_FIELDS = [
    "successful_update", "tokens_seen", "val_loss_numerator", "val_loss_denominator", "val_loss",
    "perplexity", "eval_mode", "wall_seconds",
]


# ----- data --------------------------------------------------------------------

_ARTICLE_HEADING = re.compile(r"^ = [^=].* = $")


def _articles(rows):
    """Group WikiText rows into articles at top-level ' = Title = ' headings."""
    current = []
    for row in rows:
        if _ARTICLE_HEADING.match(row.rstrip("\n")) and current:
            yield "".join(current)
            current = []
        current.append(row)
    if current:
        yield "".join(current)


def _pack(tokenizer, rows, seq_len, max_tokens=None):
    ids = []
    batch = []
    for article in _articles(rows):
        if not article.strip():
            continue
        batch.append(article)
        if len(batch) == 256:
            for t in tokenizer(batch, add_special_tokens=False)["input_ids"]:
                ids.extend(t + [tokenizer.eos_token_id])
            batch = []
            if max_tokens and len(ids) >= max_tokens:
                break
    if batch and not (max_tokens and len(ids) >= max_tokens):
        for t in tokenizer(batch, add_special_tokens=False)["input_ids"]:
            ids.extend(t + [tokenizer.eos_token_id])
    if max_tokens:
        ids = ids[:max_tokens]
    n_blocks = len(ids) // seq_len  # tail policy: drop the final incomplete block
    return torch.tensor(ids[: n_blocks * seq_len], dtype=torch.int32).view(n_blocks, seq_len)


def build_dataset(tokenizer, seq_len: int, max_train_tokens: int, val_blocks: int) -> dict:
    key = f"wt103-{DATASET_REVISION[:8]}-qwen-{MODEL_REVISION[:8]}-L{seq_len}-T{max_train_tokens}-V{val_blocks}"
    path = CACHE_DIR / f"{key}.pt"
    if path.exists():
        return torch.load(path)
    from datasets import load_dataset

    ds = load_dataset(DATASET_ID, DATASET_CONFIG, revision=DATASET_REVISION)
    train = _pack(tokenizer, ds["train"]["text"], seq_len, max_train_tokens)
    val = _pack(tokenizer, ds["validation"]["text"], seq_len)[:val_blocks]
    bundle = {
        "train": train,
        "val": val,
        "train_sha256": hashlib.sha256(train.numpy().tobytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val.numpy().tobytes()).hexdigest(),
        "key": key,
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(bundle, tmp)
    tmp.rename(path)
    return bundle


# ----- model -------------------------------------------------------------------


def build_model(mode: str, rank: int, targets: list[str], seed: int, device, method: str = "lora"):
    from transformers import AutoModelForCausalLM

    # Open decision 1 (docs/precision.md): frozen base loaded as FP32 in every
    # mode; checkpoint storage dtype is BF16 and is recorded, not recovered.
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32, attn_implementation="sdpa"
    ).to(device)
    model.config.use_cache = False
    coverage = None
    if mode in TE_MODES:
        coverage = fp8_backend.convert_linears_to_te(model)
    torch.manual_seed(seed)
    if method == "full":  # X06: every weight trains (FP32 master weights; bf16 = autocast compute)
        for p in model.parameters():
            p.requires_grad_(True)
        return model, coverage
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
        target_modules=targets, use_rslora=False,
    )
    model = get_peft_model(model, cfg)
    return model, coverage


def lora_attachment_report(model) -> list[dict]:
    rows = []
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and hasattr(module, "base_layer"):
            base = module.base_layer
            rows.append({
                "module": name,
                "lora_wrapper": type(module).__module__ + "." + type(module).__name__,
                "base_layer": type(base).__module__ + "." + type(base).__name__,
                "base_is_te": fp8_backend.TE_AVAILABLE and isinstance(base, fp8_backend.te.Linear),
                "lora_A_shape": list(module.lora_A["default"].weight.shape),
                "lora_B_shape": list(module.lora_B["default"].weight.shape),
                "lora_dtype": str(module.lora_A["default"].weight.dtype),
            })
    return rows


# ----- loss / eval -------------------------------------------------------------


def loss_sum(model, ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Token-sum next-token NLL in FP32 and its valid-target count (§12.1)."""
    logits = model(input_ids=ids).logits
    targets = ids[:, 1:]
    nll = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)).float(), targets.reshape(-1).long(), reduction="sum"
    )
    return nll, targets.numel()


@torch.no_grad()
def evaluate(model, policy, val: torch.Tensor, micro: int, device) -> tuple[float, int]:
    model.eval()
    num, den = 0.0, 0
    for i in range(0, len(val), micro):
        ids = val[i : i + micro].to(device, non_blocking=True)
        with policy.forward_context():
            s, n = loss_sum(model, ids)
        num += float(s)
        den += n
    model.train()
    return num, den


# ----- parameter audit ---------------------------------------------------------


def snapshot_params(model) -> dict:
    return {n: p.detach().to("cpu", copy=True) for n, p in model.named_parameters()}


def audit_params(model, before: dict, optimizer) -> dict:
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    opt_ids = {id(p) for g in optimizer.param_groups for p in g["params"]}
    changed_trainable, changed_frozen, frozen_with_grad = [], [], []
    max_frozen_diff = 0.0
    for n, p in model.named_parameters():
        same = torch.equal(p.detach().cpu(), before[n])
        if n in trainable:
            if not same:
                changed_trainable.append(n)
        else:
            if not same:
                changed_frozen.append(n)
                max_frozen_diff = max(max_frozen_diff, float((p.detach().cpu() - before[n]).abs().max()))
            if p.grad is not None:
                frozen_with_grad.append(n)
    non_lora_trainable = sorted(n for n in trainable if "lora_" not in n)
    return {
        "n_parameters_total": sum(p.numel() for p in model.parameters()),
        "n_parameters_trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "n_tensors_trainable": len(trainable),
        "n_tensors_frozen": sum(1 for _ in model.parameters()) - len(trainable),
        "non_lora_trainable_tensors": non_lora_trainable,
        "optimizer_params_equal_trainable": opt_ids == {id(p) for p in model.parameters() if p.requires_grad},
        "n_trainable_tensors_changed": len(changed_trainable),
        "trainable_tensors_unchanged": sorted(trainable - set(changed_trainable)),
        "n_frozen_tensors_changed": len(changed_frozen),
        "frozen_tensors_changed": changed_frozen[:50],
        "max_abs_change_frozen": max_frozen_diff,
        "frozen_tensors_with_grad": frozen_with_grad[:50],
        "only_lora_weights_updated": (
            not changed_frozen and not non_lora_trainable and not frozen_with_grad
            and len(changed_trainable) == len(trainable)
        ),
    }


# ----- update-space and FP8 telemetry (X03/X04/X06) -----------------------------

_PROJ = re.compile(r"layers\.(\d+)\.(self_attn|mlp)\.(\w+_proj)$")


def projection_weights(model) -> dict:
    """{layers.i.q_proj: (module, W0 parameter)} for every decoder projection, LoRA or full."""
    out = {}
    for name, m in model.named_modules():
        hit = _PROJ.search(name)
        if not hit:
            continue
        base = m.base_layer if hasattr(m, "base_layer") else m
        if hasattr(base, "weight"):
            out[f"layers.{hit.group(1)}.{hit.group(3)}"] = (m, base.weight)
    return out


@torch.no_grad()
def lora_delta(module) -> torch.Tensor | None:
    """deltaW = (alpha/r) B A in the original [out, in] weight shape, FP32."""
    if not hasattr(module, "lora_A") or "default" not in module.lora_A:
        return None
    a = module.lora_A["default"].weight.float()
    b = module.lora_B["default"].weight.float()
    return module.scaling["default"] * (b @ a)


@torch.no_grad()
def weight_update_rows(model, before: dict | None, method: str, update: int) -> list[dict]:
    rows = []
    names = {id(p): n for n, p in model.named_parameters()}
    for key, (m, w) in projection_weights(model).items():
        if method == "lora":
            d = lora_delta(m)
            if d is None:
                continue
            w0 = w.float()
        else:
            n = names.get(id(w))
            if before is None or n not in before:
                continue
            w0 = before[n].to(w.device).float()
            d = w.float() - w0
        dn, wn = float(d.norm()), float(w0.norm())
        rows.append({"update": update, "layer": key, "deltaW_fro": dn, "W0_fro": wn,
                     "deltaW_rel": dn / max(wn, 1e-12)})
    return rows


FP8_TELEMETRY_LAYERS = re.compile(r"layers\.(0|7|14|21|27)\.(self_attn\.(q_proj|v_proj)|mlp\.down_proj)")
FP8_FWD_ROLE = {0: "input", 1: "weight", 2: "output"}
FP8_BWD_ROLE = {0: "grad_output", 1: "grad_input"}


def fp8_meta_rows(model, update: int, pattern=FP8_TELEMETRY_LAYERS) -> list[dict]:
    """TE delayed-scaling state (amax history, scale) of selected te.Linear modules.

    Reads te.Linear.fp8_meta['scaling_fwd'/'scaling_bwd'] (TE 1.x/2.x DelayedScaling). Rows are
    skipped, not guessed, if this TE build exposes different internals.
    """
    if not fp8_backend.TE_AVAILABLE:
        return []
    rows = []
    for name, m in model.named_modules():
        if not isinstance(m, fp8_backend.te.Linear) or not pattern.search(name):
            continue
        meta = getattr(m, "fp8_meta", None) or {}
        for key, roles in (("scaling_fwd", FP8_FWD_ROLE), ("scaling_bwd", FP8_BWD_ROLE)):
            st = meta.get(key)
            ah, sc = getattr(st, "amax_history", None), getattr(st, "scale", None)
            if ah is None or sc is None:
                continue
            ah, sc = ah.detach().float().cpu(), sc.detach().float().cpu()
            for j in range(sc.numel()):
                rows.append({"update": update, "module": _PROJ.search(name.removesuffix(".base_layer")).group(0)
                             if _PROJ.search(name.removesuffix(".base_layer")) else name,
                             "direction": key, "tensor": roles.get(j, str(j)),
                             "amax_latest": float(ah[0, j]), "amax_history_max": float(ah[:, j].max()),
                             "scale": float(sc[j]), "history_len": ah.shape[0]})
    return rows


# ----- profiling ---------------------------------------------------------------


def kernel_table(prof) -> list[dict]:
    rows = []
    for evt in prof.key_averages():
        if evt.device_type != torch.autograd.DeviceType.CUDA:
            continue
        t = getattr(evt, "self_device_time_total", None) or getattr(evt, "self_cuda_time_total", 0)
        rows.append({
            "kernel": evt.key,
            "calls": evt.count,
            "device_time_us": round(float(t), 2),
            "class": fp8_backend.classify_kernel(evt.key),
        })
    rows.sort(key=lambda r: -r["device_time_us"])
    return rows


# ----- main --------------------------------------------------------------------


# CPU path exists only for the login-node smoke test (DIPDESK_DEVICE=cpu, fp32, gloo); all results use CUDA.
_ON_GPU = os.environ.get("DIPDESK_DEVICE", "cuda") == "cuda"


def _sync():
    if _ON_GPU:
        torch.cuda.synchronize()


def _mem(kind: str) -> int:
    if not _ON_GPU:
        return 0
    return {"allocated": torch.cuda.memory_allocated, "peak_allocated": torch.cuda.max_memory_allocated,
            "peak_reserved": torch.cuda.max_memory_reserved}[kind]()


def lr_at(update: int, total: int, peak: float, warmup_frac: float) -> float:
    warm = max(1, round(total * warmup_frac))
    if update < warm:
        return peak * (update + 1) / warm
    progress = (update - warm) / max(1, total - warm)
    return peak * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def environment() -> dict:
    import peft
    import transformers

    env = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "transformer_engine": getattr(fp8_backend._te_root, "__version__", None) if fp8_backend.TE_AVAILABLE else None,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    try:
        env["code_sha"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parents[1], text=True
        ).strip()
        env["code_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--", "src", "scripts"], cwd=Path(__file__).parents[1], text=True
        ).strip())
    except Exception:
        env["code_sha"] = None
    return env


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mode", required=True, choices=["fp32", "bf16", "fp16", "bf16_te", "fp8_te"])
    p.add_argument("--method", default="lora", choices=["lora", "full"],
                   help="lora (default) or full fine-tuning (X06; every weight trains)")
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--targets", default="q_proj,v_proj")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--updates", type=int, default=200, help="successful optimizer updates")
    p.add_argument("--global-batch", type=int, default=32)
    p.add_argument("--micro", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--eval-every", type=int, default=25)
    p.add_argument("--val-blocks", type=int, default=128)
    p.add_argument("--max-train-tokens", type=int, default=8_000_000)
    p.add_argument("--attempt-budget-factor", type=float, default=1.25,
                   help="stop after updates*factor attempts (FP16 skip budget, open decision 4)")
    p.add_argument("--max-consecutive-skips", type=int, default=50,
                   help="FAILED_NUMERICAL after this many consecutive skipped updates (open decision 3)")
    p.add_argument("--profile-update", type=int, default=-1,
                   help="torch.profiler trace of this successful-update index (after warmup)")
    p.add_argument("--nsys-range", action="store_true",
                   help="cudaProfilerStart/Stop around the profiled update for nsys --capture-range")
    p.add_argument("--save-at", default="",
                   help="comma list of successful-update counts at which to save trainable (LoRA) weights "
                        "to ckpt/u<N>.pt (0 = before training); X03/X04 fixed-checkpoint probes")
    p.add_argument("--fp8-log-every", type=int, default=0,
                   help="fp8_te: write TE amax/scale of selected layers to fp8_scaling.csv every N updates")
    p.add_argument("--fp8-amax-history-len", type=int, default=None, help="X07 intervention (default recipe: 16)")
    p.add_argument("--fp8-format", default=None, choices=["HYBRID", "E4M3"], help="X07 intervention (default HYBRID)")
    p.add_argument("--fp8-margin", type=int, default=None)
    p.add_argument("--study", default="P2-pilot (stand-in runner, not X01)")
    p.add_argument("--run-prefix", default="P2PILOT")
    p.add_argument("--out", required=True)
    p.add_argument("--run-id", default=None)
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    # Data parallel (X05) when launched by torchrun with WORLD_SIZE > 1: every rank sees the same
    # global batch order; rank k runs microbatches [k*accum/W, (k+1)*accum/W). Global batch, LR,
    # update count and token-sum loss normalisation are unchanged, so the logical workload is the
    # same at every GPU count.
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    is_main = rank == 0
    device = torch.device("cuda", local_rank) if _ON_GPU else torch.device("cpu")
    if world > 1:
        if _ON_GPU:
            torch.cuda.set_device(local_rank)
            dist.init_process_group("nccl", device_id=device)
        else:
            dist.init_process_group("gloo")
    accum = args.global_batch // args.micro
    assert accum * args.micro == args.global_batch
    if accum % world:
        raise SystemExit(f"gradient accumulation {accum} not divisible by world size {world}")
    local_accum = accum // world
    if args.method == "full" and args.mode not in ("fp32", "bf16"):
        raise SystemExit("full fine-tuning is implemented for fp32 and bf16 only (X06)")
    rank_tag = f"r{args.rank}" if args.method == "lora" else "fullft"
    run_id = args.run_id or (
        f"{args.run_prefix}-qwen15b-wt103-{rank_tag}-{args.mode}-s{args.seed}-g{world}-"
        f"{os.environ.get('SLURM_JOB_ID', 'local')}"
    )
    out = Path(args.out) / run_id
    if is_main:
        out.mkdir(parents=True, exist_ok=False)  # never overwrite a run (§1.3 rule 7)
    save_at = {int(x) for x in args.save_at.split(",") if x.strip()}
    recipe_cfg = None
    if args.mode == "fp8_te":
        defaults = fp8_backend.FP8RecipeConfig()
        recipe_cfg = fp8_backend.FP8RecipeConfig(
            amax_history_len=args.fp8_amax_history_len or defaults.amax_history_len,
            fp8_format=args.fp8_format or defaults.fp8_format,
            margin=defaults.margin if args.fp8_margin is None else args.fp8_margin,
        )
    config = {
        "run_id": run_id,
        "study": args.study,
        "model": {"id": MODEL_ID, "revision": MODEL_REVISION, "load_dtype": "float32", "source_dtype": "bfloat16"},
        "dataset": {"id": DATASET_ID, "config": DATASET_CONFIG, "revision": DATASET_REVISION,
                    "train": f"article-ordered prefix, first {args.max_train_tokens} tokens",
                    "val": f"first {args.val_blocks} blocks of validation split",
                    "eos_between_articles": True, "tail_policy": "drop"},
        "method": ({"name": "lora", "rank": args.rank, "alpha": args.rank, "dropout": 0.0,
                    "targets": args.targets.split(","), "init": "peft_default"} if args.method == "lora"
                   else {"name": "full_ft", "trainable": "all parameters (tied embedding/lm_head counted once)"}),
        "training": {"updates": args.updates, "global_batch_sequences": args.global_batch,
                     "microbatch_sequences": args.micro, "gradient_accumulation": accum, "seq_len": args.seq_len,
                     "lr": args.lr, "scheduler": "linear_warmup_cosine", "warmup_frac": args.warmup_frac,
                     "optimizer": "AdamW(fused=False, foreach=False)", "weight_decay": args.weight_decay,
                     "max_grad_norm": args.max_grad_norm, "seed": args.seed, "eval_every": args.eval_every,
                     "attempt_budget_factor": args.attempt_budget_factor,
                     "max_consecutive_skips": args.max_consecutive_skips, "save_at": sorted(save_at)},
        "distributed": {"world_size": world, "backend": "nccl DDP" if world > 1 else None,
                        "microbatches_per_rank": local_accum,
                        "fp8_amax_reduction": "none (per-rank TE delayed scaling)" if world > 1 else None},
        "precision": {"mode": args.mode, "fp8_recipe": recipe_cfg.__dict__ if recipe_cfg else None},
        "argv": sys.argv,
    }
    if is_main:
        (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    run = {"run_id": run_id, "status": "RUNNING", "environment": environment(), "started": time.time(),
           "profile_update": args.profile_update}

    def write_run():
        if is_main:
            (out / "run.json").write_text(json.dumps(run, indent=2, default=str) + "\n")

    write_run()

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
    if world > 1 and not is_main:
        dist.barrier()  # rank 0 builds the dataset cache first
    data = build_dataset(tok, args.seq_len, args.max_train_tokens, args.val_blocks)
    if world > 1 and is_main:
        dist.barrier()
    run["data"] = {k: data[k] for k in ("key", "train_sha256", "val_sha256")}
    run["data"]["train_blocks"] = len(data["train"])
    run["data"]["val_blocks"] = len(data["val"])

    policy = build_precision_policy(args.mode, fp8_recipe=recipe_cfg) if recipe_cfg else build_precision_policy(args.mode)
    model, coverage = build_model(args.mode, args.rank, args.targets.split(","), args.seed, device, args.method)
    attach = lora_attachment_report(model)
    if is_main:
        (out / "coverage.json").write_text(json.dumps(
            {"te_conversion": coverage, "lora_attachment": attach}, indent=2) + "\n")
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay, fused=False, foreach=False)
    before = snapshot_params(model)
    if world > 1:
        from torch.nn.parallel import DistributedDataParallel as DDP

        fwd_model = DDP(model, device_ids=[local_rank] if _ON_GPU else None, broadcast_buffers=False)
    else:
        fwd_model = model

    g = torch.Generator().manual_seed(args.seed)
    order = torch.randperm(len(data["train"]), generator=g)
    needed = int(args.updates * args.attempt_budget_factor) + 1
    if needed * args.global_batch > len(order):
        raise SystemExit(f"need {needed * args.global_batch} blocks, have {len(order)}; raise --max-train-tokens")
    first_ids = data["train"][order[: args.global_batch]]
    run["first_global_batch_sha256"] = hashlib.sha256(first_ids.numpy().tobytes()).hexdigest()

    tf = open(out / "train.csv" if is_main else os.devnull, "w", newline="")
    ef = open(out / "eval.csv" if is_main else os.devnull, "w", newline="")
    tw = csv.DictWriter(tf, TRAIN_FIELDS)
    ew = csv.DictWriter(ef, EVAL_FIELDS)
    tw.writeheader()
    ew.writeheader()
    fp8_rows, delta_rows = [], []
    do_fp8_log = args.mode == "fp8_te" and args.fp8_log_every > 0

    def save_ckpt(update):
        if not is_main:
            return
        (out / "ckpt").mkdir(exist_ok=True)
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
                   out / "ckpt" / f"u{update}.pt")
        if args.method == "lora":
            delta_rows.extend(weight_update_rows(model, None, "lora", update))

    t0 = time.time()

    def do_eval(update, tokens):
        vl = float("nan")
        if is_main:
            num, den = evaluate(model, policy, data["val"], args.micro, device)
            vl = num / den
            ew.writerow({"successful_update": update, "tokens_seen": tokens, "val_loss_numerator": num,
                         "val_loss_denominator": den, "val_loss": vl,
                         "perplexity": math.exp(vl) if vl < 50 else math.inf, "eval_mode": "full_val_subset",
                         "wall_seconds": time.time() - t0})
            ef.flush()
            print(f"[eval] update {update} val_loss {vl:.5f}", flush=True)
        if world > 1:
            v = torch.tensor([vl], device=device)
            dist.broadcast(v, 0)
            vl = float(v)
        return vl

    tokens_seen = 0
    status, failure = "COMPLETED", None
    if _ON_GPU:
        torch.cuda.reset_peak_memory_stats()
    try:
        do_eval(0, 0)
        if 0 in save_at:
            save_ckpt(0)
        cursor = 0
        prof = None
        while policy.successful_updates < args.updates:
            if policy.attempted_steps >= needed - 1:
                status, failure = "FAILED_NUMERICAL", f"attempt budget {needed - 1} exhausted"
                break
            profiling = is_main and policy.successful_updates == args.profile_update and prof is None
            if profiling:
                if args.nsys_range:
                    torch.cuda.cudart().cudaProfilerStart()
                prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                    record_shapes=True,
                )
                prof.__enter__()
            _sync()
            ts = time.time()
            update = policy.successful_updates
            for group in opt.param_groups:
                group["lr"] = lr_at(update, args.updates, args.lr, args.warmup_frac)
            idx = order[cursor * args.global_batch : (cursor + 1) * args.global_batch]
            cursor += 1
            batch = data["train"][idx]
            denom = args.global_batch * (args.seq_len - 1)
            opt.zero_grad(set_to_none=True)
            num_t = torch.zeros((), device=device, dtype=torch.float64)
            for j in range(local_accum):
                m = rank * local_accum + j
                ids = batch[m * args.micro : (m + 1) * args.micro].to(device, non_blocking=True)
                sync = world == 1 or j == local_accum - 1
                with contextlib.nullcontext() if sync else fwd_model.no_sync():
                    with policy.forward_context():
                        s, n = loss_sum(fwd_model, ids)
                    # DDP averages grads over ranks; x world keeps the global token-sum normalisation.
                    policy.backward(s * world / denom)
                num_t += s.detach().double()
            if world > 1:
                dist.all_reduce(num_t)
            num = float(num_t)
            policy.unscale_once_if_needed(opt)
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, args.max_grad_norm)
            rec = policy.optimizer_step_and_update_scaler(opt)
            _sync()
            if profiling:
                prof.__exit__(None, None, None)
                if args.nsys_range:
                    torch.cuda.cudart().cudaProfilerStop()
                prof.export_chrome_trace(str(out / "profile_trace.json"))
                kt = kernel_table(prof)
                with open(out / "profile_kernels.csv", "w", newline="") as f:
                    w = csv.DictWriter(f, ["kernel", "calls", "device_time_us", "class"])
                    w.writeheader()
                    w.writerows(kt)
                (out / "profile_ops.txt").write_text(
                    prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=60)
                )
            step_s = time.time() - ts
            tokens_seen += denom if rec.did_step else 0
            row = record_as_row(rec)
            tw.writerow({
                "attempted_step": rec.attempted_step, "successful_update": rec.successful_update,
                "train_tokens_seen": tokens_seen, "loss_numerator": num, "loss_denominator": denom,
                "loss": num / denom, "lr": opt.param_groups[0]["lr"], "grad_norm": float(grad_norm),
                "scaler_value": row["scale_after"], "optimizer_step_skipped": rec.optimizer_step_skipped,
                "grad_finite": rec.grad_finite, "scale_before": row["scale_before"],
                "scale_after": row["scale_after"], "step_seconds": step_s,
                "allocated_bytes": _mem("allocated"),
            })
            if rec.attempted_step % 10 == 0:
                tf.flush()
                if is_main:
                    print(f"[train] attempt {rec.attempted_step} update {rec.successful_update} "
                          f"loss {num / denom:.4f} gnorm {float(grad_norm):.3g} skip {rec.optimizer_step_skipped} "
                          f"scale {row['scale_after']} {step_s:.2f}s", flush=True)
            if do_fp8_log and is_main and rec.did_step and (
                    rec.successful_update % args.fp8_log_every == 0 or rec.successful_update <= 5):
                fp8_rows.extend(fp8_meta_rows(model, rec.successful_update))
            if rec.did_step and rec.successful_update in save_at:
                save_ckpt(rec.successful_update)
            if policy.consecutive_skips >= args.max_consecutive_skips:
                status, failure = "FAILED_NUMERICAL", f"{policy.consecutive_skips} consecutive skipped updates"
                break
            if rec.did_step and (rec.successful_update % args.eval_every == 0 or rec.successful_update == args.updates):
                vl = do_eval(rec.successful_update, tokens_seen)
                if not math.isfinite(vl):
                    status, failure = "FAILED_NUMERICAL", f"nonfinite validation loss at update {rec.successful_update}"
                    break
    except torch.cuda.OutOfMemoryError as exc:
        status, failure = "FAILED_OOM", str(exc)[:500]
    finally:
        tf.close()
        ef.close()

    def write_rows(name, rows):
        if is_main and rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    write_rows("fp8_scaling.csv", fp8_rows)
    final_delta = weight_update_rows(model, before, args.method, policy.successful_updates)
    write_rows("deltaW.csv", delta_rows + [r for r in final_delta
                                           if not any(d["update"] == r["update"] for d in delta_rows)])
    if is_main:
        audit = audit_params(model, before, opt)
        (out / "param_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        policy.write_manifest(out / "precision.json", model, opt)
    peak = torch.tensor([_mem("peak_allocated"), _mem("peak_reserved")], device=device)
    if world > 1:
        dist.all_reduce(peak, op=dist.ReduceOp.MAX)
    run.update({
        "status": status, "failure": failure, "finished": time.time(),
        "attempted_steps": policy.attempted_steps, "successful_updates": policy.successful_updates,
        "skipped_steps": policy.skipped_steps, "train_tokens_seen": tokens_seen,
        "peak_allocated_bytes": int(peak[0]), "peak_reserved_bytes": int(peak[1]),
        "peak_memory_scope": "max over ranks" if world > 1 else "single GPU",
        "world_size": world,
        "only_lora_weights_updated": audit["only_lora_weights_updated"] if is_main else None,
    })
    write_run()
    if is_main:
        print(json.dumps({k: run[k] for k in ("run_id", "status", "failure", "successful_updates", "skipped_steps",
                                              "only_lora_weights_updated")}), flush=True)
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()
    return 0 if status == "COMPLETED" else 2


if __name__ == "__main__":
    sys.exit(main())

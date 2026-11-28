"""Training loop for arms A3 and A4 (from the tabletop training design §4).

A fixed number of optimizer steps, two parameter groups (LoRA, XYZ branch), linear warm-up
then cosine decay, gradient accumulation and periodic checkpoints. Validation (and with it
``best.pt``) is disabled until the Phase 2 evaluator exists: run with ``val.every = 0``.

Files in the output folder (all flushed as they are written, so progress can be watched):
``metrics.jsonl`` (one line per logged step and per validation), ``last.pt``, ``best.pt``,
``train_config.json``, and ``done.json`` once training has finished.
"""

from __future__ import annotations

import datetime
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from msg_data.dataset import load_instructions

from .build import build_model, param_groups, set_trainable, trainable_state
from .collate import Collator, InstructionDataset
from .config import TrainCfg
from .loss import answer_loss


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up to 1, then cosine to 0."""
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(total - warmup, 1)))


def infinite(loader):
    while True:
        yield from loader


def training_instructions(cfg: TrainCfg, run_dir) -> list:
    """The training instructions, or the fixed random subset of ``train.limit_train`` of them."""
    ins = load_instructions(run_dir, cfg.train.train_split)
    if cfg.train.limit_train:
        rng = np.random.default_rng(cfg.train.seed)
        ins = [ins[i] for i in rng.permutation(len(ins))[: cfg.train.limit_train]]
    return ins


def validate(model, processor, run_dir, instructions: list, arm: str, cfg: TrainCfg, log=None) -> dict:
    """Not available yet: navigation validation needs the Phase 2 evaluator (valid-region
    success, refusal precision/recall) and a decision on how ``best.pt`` is chosen. Until then,
    train with ``val.every = 0``."""
    raise NotImplementedError("navigation validation needs the Phase 2 evaluator; set val.every = 0 for now")


def train(cfg: TrainCfg, arm: str, run_dir, out_dir, device: str = "cuda", resume: bool = False, log=print) -> dict:
    if arm not in ("A3", "A4"):
        raise ValueError("only arms A3 and A4 are trained")
    if cfg.val.every > 0:  # fail now, not at the first validation hours into the run
        raise NotImplementedError("navigation validation needs the Phase 2 evaluator; set val.every = 0 for now")
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)

    model, processor = build_model(cfg, arm, device)
    counts = set_trainable(model)
    if cfg.train.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    log(f"[model] {cfg.model.repo}@{cfg.revision()[:8]} arm {arm}: LoRA {counts['lora'] / 1e6:.1f}M, "
        f"XYZ branch {counts['geo'] / 1e6:.1f}M trainable, {counts['frozen'] / 1e9:.2f}B frozen")

    train_ins = training_instructions(cfg, run_dir)
    if cfg.val.use_train_subset:
        val_ins = train_ins[: cfg.val.n]
    else:
        val_ins = load_instructions(run_dir, cfg.val.split)
        val_ins = [val_ins[i] for i in np.random.default_rng(0).permutation(len(val_ins))[: cfg.val.n]]  # fixed subset
    if not train_ins:
        raise RuntimeError(f"no instructions in split {cfg.train.train_split!r} of {run_dir}")
    log(f"[data] {len(train_ins)} training instructions, {len(val_ins)} validation instructions")

    ds = InstructionDataset(run_dir, train_ins, processor, use_xyz=arm == "A4", train=True, z_only=cfg.geo.z_only)
    gen = torch.Generator().manual_seed(cfg.train.seed)
    loader = torch.utils.data.DataLoader(
        ds, batch_size=cfg.train.micro_batch, shuffle=True, drop_last=len(ds) >= cfg.train.micro_batch,
        num_workers=cfg.train.num_workers, collate_fn=Collator(ds.pad_id, train=True, max_seq_len=cfg.train.max_seq_len),
        generator=gen, persistent_workers=cfg.train.num_workers > 0)
    batches = infinite(loader)

    groups = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.999))
    base_lrs = [g["lr"] for g in groups]
    params = [p for g in groups for p in g["params"]]
    total, warmup = cfg.train.steps, int(round(cfg.optim.warmup_fraction * cfg.train.steps))

    step, best, gpu_seconds = 0, {"median_cm": float("inf"), "step": -1}, 0.0
    last = out_dir / "last.pt"
    if resume and last.exists():
        ckpt = torch.load(last, map_location="cpu", weights_only=False)
        from .build import load_trainable_state

        load_trainable_state(model, ckpt["trainable"])
        opt.load_state_dict(ckpt["optimizer"])
        step, best, gpu_seconds = ckpt["step"], ckpt["best"], ckpt.get("gpu_seconds", 0.0)
        log(f"[resume] from step {step}")
    (out_dir / "train_config.json").write_text(json.dumps({"arm": arm, "run": str(run_dir), "config": cfg.to_dict(),
                                                            "revision": cfg.revision(), "params": counts}, indent=1))
    metrics = open(out_dir / "metrics.jsonl", "a", buffering=1)

    def save(path, with_optimizer=True):
        """``last.pt`` carries the optimizer state for resuming; ``best.pt`` only the weights."""
        tmp = Path(str(path) + ".tmp")
        torch.save({"trainable": trainable_state(model), "optimizer": opt.state_dict() if with_optimizer else None,
                    "step": step, "best": best, "arm": arm, "config": cfg.to_dict(), "gpu_seconds": gpu_seconds}, tmp)
        tmp.rename(path)

    def run_validation():
        nonlocal best
        if not val_ins:
            return None
        t = time.time()
        val = validate(model, processor, run_dir, val_ins, arm, cfg)
        num = lambda x: float("nan") if x is None else float(x)  # noqa: E731
        rec = {"type": "val", "step": step, "median_cm": num(val.get("median_cm")), "mean_cm": num(val.get("mean_cm")),
               "failure_rate": num(val.get("failure_rate")), "success@2cm": num(val.get("success@2cm")),
               "point_median_cm": num(val["by_mode"]["point"].get("median_cm")),
               "object_median_cm": num(val["by_mode"]["object"].get("median_cm")), "seconds": time.time() - t}
        metrics.write(json.dumps(rec) + "\n")
        log(f"[val] step {step}: median {rec['median_cm']:.2f} cm (point {rec['point_median_cm']:.2f}, object "
            f"{rec['object_median_cm']:.2f}), mean {rec['mean_cm']:.2f} cm, failures {rec['failure_rate']:.1%} ({rec['seconds']:.0f}s)")
        med = rec["median_cm"] if np.isfinite(rec["median_cm"]) else float("inf")
        # A model that fails to answer is worse than any that answers: rank by failures first.
        score = med + 1000.0 * rec["failure_rate"]
        if score < best.get("score", float("inf")):
            best = {"median_cm": med, "step": step, "score": score, "failure_rate": rec["failure_rate"]}
            save(out_dir / "best.pt", with_optimizer=False)
        return rec

    model.train()
    t_start = t_log = time.time()
    loss_acc, n_acc = 0.0, 0
    while step < total:
        factor = lr_factor(step, total, warmup)
        for g, base in zip(opt.param_groups, base_lrs):
            g["lr"] = base * factor
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.train.accumulation):
            batch = next(batches)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch["inputs"].items()}
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                loss = answer_loss(model, inputs)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            (loss / cfg.train.accumulation).backward()
            loss_acc, n_acc = loss_acc + float(loss.detach()), n_acc + 1
        grad_norm = float(torch.nn.utils.clip_grad_norm_(params, cfg.optim.grad_clip if cfg.optim.grad_clip > 0 else float("inf")))
        opt.step()
        step += 1
        if step % cfg.train.log_every == 0 or step == total:
            now = time.time()
            rec = {"type": "train", "step": step, "loss": loss_acc / n_acc, "grad_norm": grad_norm,
                   "lr_lora": opt.param_groups[0]["lr"], "sec_per_step": (now - t_log) / max(n_acc / cfg.train.accumulation, 1),
                   "gpu_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else 0.0}
            metrics.write(json.dumps(rec) + "\n")
            log(f"[train] step {step}/{total} loss {rec['loss']:.4f} grad {grad_norm:.2f} lr {rec['lr_lora']:.2e} "
                f"{rec['sec_per_step']:.2f} s/step, peak {rec['gpu_mem_gb']:.1f} GB")
            loss_acc, n_acc, t_log = 0.0, 0, now
        if step % cfg.train.save_every == 0 or step == total:
            gpu_seconds += time.time() - t_start
            t_start = time.time()
            save(last)
        if cfg.val.every > 0 and (step % cfg.val.every == 0 or step == total):
            run_validation()
            model.train()
            t_log = time.time()
    gpu_seconds += time.time() - t_start
    done = {"done": True, "arm": arm, "steps": step, "best": best, "gpu_hours": gpu_seconds / 3600.0,
            "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out_dir / "done.json").write_text(json.dumps(done, indent=1))
    metrics.close()
    log(f"[done] {step} steps, best val median {best['median_cm']:.2f} cm at step {best['step']}, {done['gpu_hours']:.2f} GPU-hours")
    return done

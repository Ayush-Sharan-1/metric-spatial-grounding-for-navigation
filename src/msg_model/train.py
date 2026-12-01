"""Training loop for arms A3 and A4 (from the tabletop training design §4).

A fixed number of optimizer steps, two parameter groups (LoRA, XYZ branch), linear warm-up
then cosine decay, gradient accumulation and periodic checkpoints. Every ``val.every`` steps a
fixed subset of ``val.n`` instructions is decoded and scored with the Phase 2 evaluator
(``msg_data.evaluate``); ``best.pt`` keeps the version with the highest share of correct
answers (the right point at the training tolerance, or a refusal where one is due; user
decision). Measuring questions (answers in metres), if any, are reported by median error.

Files in the output folder (all flushed as they are written, so progress can be watched):
``metrics.jsonl`` (one line per logged step and per validation), ``last.pt``, ``best.pt``,
``train_config.json``, and ``done.json`` once training has finished.
"""

from __future__ import annotations

import datetime
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from msg_data.dataset import attach_reasoning, load_instructions, load_measure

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
    """The training instructions (plus the measuring questions if ``train.measure``), or the
    fixed random subset of ``train.limit_train`` of them."""
    ins = load_instructions(run_dir, cfg.train.train_split)
    if cfg.train.measure:
        ins = ins + load_measure(run_dir, cfg.train.train_split)
    if cfg.train.limit_train:
        rng = np.random.default_rng(cfg.train.seed)
        ins = [ins[i] for i in rng.permutation(len(ins))[: cfg.train.limit_train]]
    if cfg.train.reasoning:
        ins = attach_reasoning(run_dir, ins, cfg.train.reasoning)
    return ins


def validate(model, processor, run_dir, instructions: list, arm: str, cfg: TrainCfg, log=None) -> dict:
    """Decode ``instructions`` and score them: waypoint prompts with the Phase 2 evaluator,
    measuring questions by absolute error. Returns ``score`` (share of waypoint prompts answered
    correctly) and headline numbers."""
    from msg_data.data_config import load_data_config
    from msg_data.evaluate import judge_records, overall_correct, summarise

    from .infer import predict
    preds = predict(model, processor, run_dir, instructions, arm, use_xyz=arm == "A4", batch_size=cfg.val.batch_size,
                    max_new_tokens=cfg.model.max_new_tokens, num_workers=0, z_only=cfg.geo.z_only, log=log)
    by_id = {p["instruction_id"]: p["pred"] for p in preds}
    way = [r for r in instructions if r.get("kind", "waypoint") == "waypoint"]
    rows = judge_records(way, by_id, run_dir, load_data_config(cfg.val.data_config)) if way else []
    s = summarise(rows) if rows else {}
    out = {"score": overall_correct(rows) if rows else None, "n_waypoint": len(rows),
           "success_train": s.get("pointing_all_feasible", {}).get("train"), "parse_rate": s.get("parse_rate"),
           "refusal_precision": s.get("refusal_precision"), "refusal_recall": s.get("refusal_recall")}
    meas = [r for r in instructions if r.get("kind") == "measure"]
    if meas:
        err = [abs(by_id[r["id"]]["value_m"] - r["answer"]["value_m"]) if by_id.get(r["id"], {}).get("type") == "distance"
               else None for r in meas]
        ok = [e for e in err if e is not None]
        out.update({"n_measure": len(meas), "measure_parse_rate": len(ok) / len(meas),
                    "measure_median_abs_err_m": float(np.median(ok)) if ok else None})
    return out


def train(cfg: TrainCfg, arm: str, run_dir, out_dir, device: str = "cuda", resume: bool = False, log=print) -> dict:
    if arm not in ("A3", "A4"):
        raise ValueError("only arms A3 and A4 are trained")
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
        if cfg.train.measure:
            val_ins = val_ins + load_measure(run_dir, cfg.val.split)
        val_ins = [val_ins[i] for i in np.random.default_rng(0).permutation(len(val_ins))[: cfg.val.n]]  # fixed subset
        if cfg.train.reasoning:
            val_ins = attach_reasoning(run_dir, val_ins, cfg.train.reasoning)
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

    step, best, gpu_seconds = 0, {"score": -1.0, "step": -1}, 0.0
    last = out_dir / "last.pt"
    if cfg.train.init_from and not (resume and last.exists()):
        from .build import load_trainable_state

        init = torch.load(cfg.train.init_from, map_location="cpu", weights_only=False)
        load_trainable_state(model, init["trainable"])
        log(f"[init] trainable weights from {cfg.train.init_from} (arm {init.get('arm')}, step {init.get('step')})")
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
        if device.startswith("cuda"):
            gc.collect()
            torch.cuda.empty_cache()  # room for generation (see the note after validation below)
        val = validate(model, processor, run_dir, val_ins, arm, cfg)
        rec = {"type": "val", "step": step, **val, "seconds": time.time() - t}
        metrics.write(json.dumps(rec) + "\n")
        fmt = lambda x: "-" if x is None else f"{100 * x:.1f}%"  # noqa: E731
        log(f"[val] step {step}: correct {fmt(val['score'])} (points {fmt(val['success_train'])}, refusal precision "
            f"{fmt(val['refusal_precision'])} recall {fmt(val['refusal_recall'])}, parsed {fmt(val['parse_rate'])})"
            + (f", measuring median error {val['measure_median_abs_err_m']}" if val.get("n_measure") else "")
            + f" ({rec['seconds']:.0f}s)")
        score = val["score"] if val["score"] is not None else -1.0
        if score > best.get("score", -1.0):
            best = {"score": score, "step": step}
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
            if device.startswith("cuda"):
                # Generation leaves cached blocks behind; on a GPU near its limit (12 GB laptop under
                # WSL) the driver then spills training into system memory, about 20x slower.
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            t_log = time.time()
    gpu_seconds += time.time() - t_start
    done = {"done": True, "arm": arm, "steps": step, "best": best, "gpu_hours": gpu_seconds / 3600.0,
            "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    (out_dir / "done.json").write_text(json.dumps(done, indent=1))
    metrics.close()
    log(f"[done] {step} steps, best val score {best['score']} at step {best['step']}, {done['gpu_hours']:.2f} GPU-hours")
    return done

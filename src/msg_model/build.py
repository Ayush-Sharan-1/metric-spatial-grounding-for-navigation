"""Load Molmo2 at a pinned revision, add LoRA and the XYZ branch per arm (training design §4).

Arms: A1 zero-shot (base model), A3 LoRA, A4 LoRA + XYZ branch.

Precision: the frozen base weights are bf16. The trainable weights (LoRA, XYZ branch) are
float32 master copies and every forward pass runs under bf16 autocast; bf16 parameters would
lose small optimizer updates.
"""

from __future__ import annotations

import re
from pathlib import Path

import torch

from .config import TrainCfg
from .geo_branch import GeoBranch, GeoVisionBackbone

ARMS = ("A1", "A3", "A4")


def load_processor(repo: str, revision: str):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(repo, revision=revision, trust_remote_code=True)
    # transformers 4.57.1 with HF_HUB_OFFLINE=1 silently returns the bare tokenizer instead of
    # Molmo2's processor (no image handling). Fail loudly rather than train on text alone.
    if not hasattr(processor, "tokenizer") or not hasattr(processor, "image_processor"):
        raise RuntimeError(f"AutoProcessor returned {type(processor).__name__}, not the Molmo2 processor "
                           "(is HF_HUB_OFFLINE set? it breaks remote-code processor loading)")
    return processor


def load_base(repo: str, revision: str, device: str = "cuda"):
    """The pretrained model in bf16, frozen, in eval mode."""
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(
        repo, revision=revision, trust_remote_code=True, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.requires_grad_(False)
    return model.to(device).eval()


def lora_target_regex(targets: list) -> str:
    """Matches the listed linear layers of the language model only (not the ViT)."""
    return r"model\.transformer\.blocks\.\d+\.(" + "|".join(re.escape(t) for t in targets) + ")"


def add_lora(model, cfg: TrainCfg):
    """Inject LoRA into the language model's linear layers, in place. Returns the adapter names."""
    from peft import LoraConfig, inject_adapter_in_model

    pattern = lora_target_regex(cfg.lora.targets)
    matched = [n for n, _ in model.named_modules() if re.fullmatch(pattern, n)]
    n_layers = len(model.model.transformer.blocks)
    if len(matched) != n_layers * len(cfg.lora.targets):
        raise RuntimeError(f"LoRA targets matched {len(matched)} modules, expected {n_layers * len(cfg.lora.targets)}; "
                           "check the module names against modeling_molmo2.py")
    lora_cfg = LoraConfig(r=cfg.lora.rank, lora_alpha=cfg.lora.alpha, lora_dropout=cfg.lora.dropout,
                          target_modules=pattern, bias="none")
    inject_adapter_in_model(lora_cfg, model)
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.data = p.data.to(torch.float32)
    return matched


def add_geo_branch(model, cfg: TrainCfg) -> GeoBranch:
    """Replace ``model.model.vision_backbone`` with the wrapper that adds the geometry tokens."""
    backbone = model.model.vision_backbone
    if isinstance(backbone, GeoVisionBackbone):
        raise RuntimeError("the geometry branch is already attached")
    geo = GeoBranch(
        vit_dim=model.config.adapter_config.hidden_size, out_dim=model.config.adapter_config.text_hidden_size,
        n_freq=cfg.geo.n_freq, lambda_min_m=cfg.geo.lambda_min_m, lambda_max_m=cfg.geo.lambda_max_m,
    ).to(device=backbone.device, dtype=torch.float32)
    model.model.vision_backbone = GeoVisionBackbone(backbone, geo)
    return geo


def is_trainable_name(name: str) -> bool:
    return "lora_" in name or ".vision_backbone.geo." in name


def set_trainable(model) -> dict:
    """Freeze everything except LoRA and the XYZ branch. Returns parameter counts."""
    counts = {"lora": 0, "geo": 0, "frozen": 0}
    for name, p in model.named_parameters():
        train = is_trainable_name(name)
        p.requires_grad_(train)
        counts["lora" if "lora_" in name else "geo" if train else "frozen"] += p.numel()
    return counts


def build_model(cfg: TrainCfg, arm: str, device: str = "cuda"):
    """(model, processor) for an arm. A1: base model. A3: + LoRA. A4: + LoRA + XYZ branch."""
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    revision = cfg.revision()
    processor = load_processor(cfg.model.repo, revision)
    model = load_base(cfg.model.repo, revision, device)
    if arm == "A4":
        add_geo_branch(model, cfg)
    if arm in ("A3", "A4"):
        add_lora(model, cfg)
        set_trainable(model)
    return model, processor


def trainable_state(model) -> dict:
    return {n: p.detach().cpu() for n, p in model.named_parameters() if is_trainable_name(n)}


def load_trainable_state(model, state: dict) -> None:
    """Load LoRA / XYZ-branch weights saved by ``trainable_state``. Every key must be used."""
    own = dict(model.named_parameters())
    missing = [n for n in own if is_trainable_name(n) and n not in state]
    unexpected = [n for n in state if n not in own]
    if missing or unexpected:
        raise RuntimeError(f"checkpoint does not match the model: missing {missing[:3]}, unexpected {unexpected[:3]}")
    with torch.no_grad():
        for n, t in state.items():
            own[n].copy_(t.to(own[n].device, own[n].dtype))


def load_checkpoint(model, path) -> dict:
    ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
    load_trainable_state(model, ckpt["trainable"])
    return ckpt


def param_groups(model, cfg: TrainCfg) -> list:
    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    geo = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    groups = [{"params": lora, "lr": cfg.optim.lora_lr, "weight_decay": cfg.optim.lora_weight_decay, "name": "lora"}]
    if geo:
        groups.append({"params": geo, "lr": cfg.optim.geo_lr, "weight_decay": cfg.optim.geo_weight_decay, "name": "geo"})
    return groups

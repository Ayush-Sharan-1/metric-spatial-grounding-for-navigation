"""Training configuration (``configs/train_v0.toml``). Unknown keys are an error."""

from __future__ import annotations

import dataclasses
import tomllib
from dataclasses import dataclass, field

from msg_data.config import ConfigError, _build, apply_override, parse_override

# Hub revisions the code was checked against. The XYZ branch patches internal code, so a
# different revision must be re-checked (training design §1).
REVISIONS = {
    "allenai/Molmo2-4B": "042abfa7a38879a376cec03d949eff0aefaa0600",
    "allenai/Molmo2-ER": "dab22564403d2607855bb1fffb0721285b445081",
}


@dataclass
class ModelCfg:
    repo: str = "allenai/Molmo2-4B"
    revision: str = ""  # empty = the pinned revision in REVISIONS
    max_new_tokens: int = 48


@dataclass
class LoraCfg:
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    # Linear layers of the language model (names from modeling_molmo2.py): fused q/k/v
    # projection, attention output, and the two MLP layers.
    targets: list = field(default_factory=lambda: ["self_attn.att_proj", "self_attn.attn_out", "mlp.ff_proj", "mlp.ff_out"])


@dataclass
class GeoCfg:
    n_freq: int = 16
    lambda_min_m: float = 0.01
    lambda_max_m: float = 4.0
    z_only: bool = False  # ablation: feed (0, 0, Z, valid)


@dataclass
class OptimCfg:
    lora_lr: float = 1e-4
    lora_weight_decay: float = 0.0
    geo_lr: float = 1e-3
    geo_weight_decay: float = 0.01
    warmup_fraction: float = 0.03
    grad_clip: float = 1.0


@dataclass
class TrainLoopCfg:
    steps: int = 3750  # optimizer steps; about 2 epochs of 60k instructions at batch 32
    micro_batch: int = 4
    accumulation: int = 8
    seed: int = 0
    max_seq_len: int = 1024
    gradient_checkpointing: bool = True
    num_workers: int = 4
    log_every: int = 10
    save_every: int = 250
    train_split: str = "train"
    limit_train: int = 0  # 0 = all instructions (set for overfit tests)
    measure: bool = False  # add the measuring questions (<run>/measure.jsonl) to training and validation
    reasoning: str = ""      # Phase 4: traces file in the run (e.g. "reasoning_named.jsonl"); attached to waypoint instructions
    init_from: str = ""      # checkpoint whose trainable weights start the run (e.g. a Phase 3 best.pt); "" = fresh LoRA


@dataclass
class ValCfg:
    every: int = 1000
    split: str = "val"
    n: int = 500
    batch_size: int = 8
    use_train_subset: bool = False  # validate on the training instructions (overfit tests)
    data_config: str = "configs/data_v0.toml"  # the label settings, for scoring (msg_data.evaluate)


@dataclass
class TrainCfg:
    model: ModelCfg = field(default_factory=ModelCfg)
    lora: LoraCfg = field(default_factory=LoraCfg)
    geo: GeoCfg = field(default_factory=GeoCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)
    train: TrainLoopCfg = field(default_factory=TrainLoopCfg)
    val: ValCfg = field(default_factory=ValCfg)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def revision(self) -> str:
        if self.model.revision:
            return self.model.revision
        if self.model.repo not in REVISIONS:
            raise ConfigError(f"no pinned revision for {self.model.repo}; set model.revision")
        return REVISIONS[self.model.repo]


def load_train_config(path=None, overrides: list | None = None) -> TrainCfg:
    data: dict = {}
    if path is not None:
        with open(path, "rb") as f:
            data = tomllib.load(f)
    for ov in overrides or []:
        p, v = parse_override(ov)
        apply_override(data, p, v)
    return _build(TrainCfg, data, "")


def train_config_from_dict(data: dict) -> TrainCfg:
    """A ``TrainCfg`` from ``TrainCfg.to_dict()`` output, e.g. the config saved in a checkpoint."""
    return _build(TrainCfg, data, "")

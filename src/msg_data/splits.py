"""Scene-level splits: test and validation scenes are never seen in training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")


def make_splits(scene_ids, n_val: int, n_test: int, seed: int) -> dict:
    """Random split by scene. The result depends only on the sorted ids and the seed."""
    ids = sorted(set(scene_ids))
    if n_val + n_test >= len(ids):
        raise ValueError(f"{len(ids)} scenes cannot hold {n_val} val + {n_test} test scenes and a training set")
    perm = np.random.default_rng(seed).permutation(len(ids))
    pick = [ids[i] for i in perm]
    return {"val": sorted(pick[:n_val]), "test": sorted(pick[n_val:n_val + n_test]), "train": sorted(pick[n_val + n_test:])}


def write_splits(path, splits: dict, note: str = "") -> None:
    Path(path).write_text(json.dumps({"note": note, **{s: splits[s] for s in SPLITS}}, indent=1) + "\n")


def load_splits(path) -> dict:
    """{scene_id: split}."""
    data = json.loads(Path(path).read_text())
    out = {}
    for s in SPLITS:
        for sid in data[s]:
            if sid in out:
                raise ValueError(f"scene {sid} is in both {out[sid]} and {s}")
            out[sid] = s
    return out

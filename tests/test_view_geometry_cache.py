"""The per-view overrule cache in ``view_geometry`` (on the InteriorGS fixture views)."""

import shutil

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")

from conftest import REPO  # noqa: E402
from msg_data import geometry as G  # noqa: E402
from msg_data.data_config import load_data_config  # noqa: E402
from msg_data.dataset import encode_depth, read_depth  # noqa: E402
from msg_data.interiorgs import view_geometry as VG  # noqa: E402


@pytest.fixture
def setup(fixture_run, tmp_path):
    cfg = load_data_config(REPO / "configs" / "data_v0.toml")
    cfg.occupancy.cache_dir = str(REPO / cfg.occupancy.cache_dir)
    src = sorted((fixture_run / "views").iterdir())[0]
    sid = src.name.rsplit("_v", 1)[0]
    if not (REPO / cfg.occupancy.cache_dir / f"{sid}.npz").exists():
        pytest.skip(f"no occupancy cache for {sid}; run scripts/build_occupancy.py")
    view = tmp_path / "views" / src.name
    shutil.copytree(src, view)
    return cfg, view, VG.scene_occupancy(sid, cfg), tmp_path / "cache"


def test_cache_matches_and_is_reused(setup, monkeypatch):
    cfg, view, occ, cache = setup
    plain = VG.view_geometry(view, cfg, occ)
    first = VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert (cache / f"{view.name}.npz").exists()

    calls = []
    real = G.overrule_obstacle_noise
    monkeypatch.setattr(G, "overrule_obstacle_noise", lambda *a, **k: calls.append(1) or real(*a, **k))
    again = VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert not calls  # read from the cache
    for k in ("depth_noise", "visible", "obstacle", "free", "clearance"):
        assert np.array_equal(plain[k], first[k]) and np.array_equal(plain[k], again[k]), k

    cfg.geometry.obstacle_min_m = 0.06  # a setting it depends on: recomputed
    VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert len(calls) == 1
    VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert len(calls) == 1  # and the new result is cached
    cfg.labels.max_unseen_frac = 0.1  # a label setting: not part of the geometry
    VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert len(calls) == 1


def test_cache_follows_the_depth(setup, monkeypatch):
    cfg, view, occ, cache = setup
    VG.view_geometry(view, cfg, occ, cache_dir=cache)
    Image.fromarray(encode_depth(read_depth(view) * 1.01)).save(view / "depth.png")  # a re-render
    calls = []
    real = G.overrule_obstacle_noise
    monkeypatch.setattr(G, "overrule_obstacle_noise", lambda *a, **k: calls.append(1) or real(*a, **k))
    VG.view_geometry(view, cfg, occ, cache_dir=cache)
    assert calls


def test_batched_overrule_is_unchanged(setup):
    cfg, view, occ, _ = setup
    vg = VG.view_geometry(view, cfg, occ)
    cam_h = float(vg["pixels"]["T_robot_cam"][2, 3])
    small = G.overrule_obstacle_noise(vg["pixels"], vg["obstacle"], vg["grid"], cam_h, batch=1000)
    assert np.array_equal(small, vg["depth_noise"])

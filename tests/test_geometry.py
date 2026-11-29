"""Floor geometry, data config and splits, on an analytic scene: the floor z = 0 and one box."""

import math

import numpy as np
import pytest

from msg_data import geometry as G
from msg_data.data_config import load_data_config
from msg_data.dataset import intrinsics_from_hfov
from msg_data.interiorgs.capture import CameraSpec, camera_pose
from msg_data.splits import load_splits, make_splits, write_splits

BOX = (np.array([2.5, -0.3, 0.0]), np.array([3.0, 0.4, 0.6]))  # 50 x 70 cm footprint, 60 cm tall


def raycast(K, W, H, T_world_cam, boxes=(BOX,)):
    """Exact z-depth of the floor z = 0 and axis-aligned boxes."""
    v, u = np.mgrid[0:H, 0:W].astype(float)
    rc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1)
    d = rc @ T_world_cam[:3, :3].T
    o = T_world_cam[:3, 3]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(d[..., 2] < 0, -o[2] / d[..., 2], np.inf)
        for lo, hi in boxes:
            t1, t2 = (lo - o) / d, (hi - o) / d
            tmin, tmax = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
            hit = (tmax >= tmin) & (tmin > 0)
            t = np.where(hit & (tmin < t), tmin, t)
    return np.where(np.isfinite(t), t, 0.0)


@pytest.fixture
def view():
    cam = CameraSpec(width=320, height=240, hfov_deg=70.0, height_m=0.8, pitch_deg=-30.0)
    K = intrinsics_from_hfov(cam.width, cam.height, cam.hfov_deg)
    _, _, T = camera_pose([0.0, 0.0], 0.0, cam)  # at the origin, facing +x
    return cam, K, T, raycast(K, cam.width, cam.height, T)


def test_robot_frame(view):
    cam, K, T, _ = view
    R = G.robot_frame(T)
    assert np.allclose(R[:3, 3], [0, 0, 0]) and np.allclose(R[:3, 0], [1, 0, 0]) and np.allclose(R[:3, 1], [0, 1, 0])
    # Tilted plane: the origin is the foot of the perpendicular from the camera.
    n = np.array([0.0, math.sin(0.1), math.cos(0.1)])
    R = G.robot_frame(T, (n, 0.0))
    assert abs(n @ R[:3, 3]) < 1e-12 and np.allclose(R[:3, 2], n) and abs(R[:3, 0] @ n) < 1e-12


def test_classify_floor_and_box(view):
    cam, K, T, depth = view
    out = G.classify_pixels(depth, K, T, obstacle_min_m=0.05, robot_height_m=1.0)
    cls, h = out["classes"], out["height"]
    floor = cls == G.FLOOR
    assert np.abs(h[floor]).max() < 0.05
    in_front = floor & (out["points_robot"][..., 0] < BOX[0][0] - 1e-6)
    assert np.abs(h[in_front]).max() < 1e-6  # exact depth: true floor points at height 0
    obs = cls == G.OBSTACLE
    assert obs.sum() > 500
    p = out["points_robot"][obs]
    lo, hi = BOX
    assert (p[:, 0] > lo[0] - 1e-6).all() and (p[:, 0] < hi[0] + 1e-6).all()
    assert (p[:, 2] <= hi[2] + 1e-6).all() and (p[:, 2] >= 0.05).all()
    # The bottom 5 cm of the box's front face counts as floor (below the obstacle band).
    assert ((cls == G.FLOOR) & (out["points_robot"][..., 0] > lo[0] - 1e-6)).any()
    # Invalid depth (0 or NaN) is unknown.
    d2 = depth.copy()
    d2[:10] = 0.0
    d2[10:12] = np.nan
    c2 = G.classify_pixels(d2, K, T)["classes"]
    assert (c2[:12] == G.UNKNOWN).all() and (c2[12:] == cls[12:]).all()


def test_obstacle_grid_visibility_and_clearance(view):
    cam, K, T, depth = view
    grid = G.Grid(res=0.02, forward=6.0, side=3.0)
    out = G.classify_pixels(depth, K, T)
    counts = G.obstacle_counts(out["points_robot"], out["classes"], grid)
    obstacle = counts > 0
    lo, hi = BOX
    ctr = grid.centres()
    in_box = (ctr[..., 0] > lo[0] - 0.02) & (ctr[..., 0] < hi[0] + 0.02) & (ctr[..., 1] > lo[1] - 0.02) & (ctr[..., 1] < hi[1] + 0.02)
    assert obstacle.any() and not (obstacle & ~in_box).any()  # footprint only where the box is
    vis = G.visible_floor(out["classes"], depth, K, out["T_robot_cam"], grid, occlusion_tol_m=0.05)
    # Floor right in front of the box is visible; floor just behind it is hidden.
    r, c = grid.cell_of(np.array([2.2, 0.0]))
    assert vis[r, c]
    r, c = grid.cell_of(np.array([3.2, 0.0]))
    assert not vis[r, c]
    # Inside the footprint, only a sliver within the occlusion tolerance of the front face
    # (whose bottom 5 cm is classed as floor) may pass.
    deep = (ctr[..., 0] > lo[0] + 0.1) & (ctr[..., 0] < hi[0]) & (ctr[..., 1] > lo[1]) & (ctr[..., 1] < hi[1])
    assert not (vis & deep).any()
    # Nearest valid floor: the closest visible floor is beyond the bottom image edge.
    near = ctr[vis][:, 0].min()
    expected = cam.height_m / math.tan(math.radians(30) + math.atan((cam.height / 2 - 0.5) / K[1, 1]))
    assert near == pytest.approx(expected, abs=0.03)
    # Clearance: 0.5 m in front of the box's front face.
    cl = G.clearance(obstacle, grid)
    r, c = grid.cell_of(np.array([lo[0] - 0.5, 0.05]))
    assert cl[r, c] == pytest.approx(0.5, abs=0.03)


def test_data_config_defaults_and_validation(tmp_path):
    cfg = load_data_config("configs/data_v0.toml")
    assert cfg.camera.height_m == [0.8, 1.0] and cfg.camera.pitch_down_deg == [15.0, 45.0]
    assert cfg.camera.hfov_deg == [60.0, 90.0] and cfg.geometry.robot_height_m == 1.0
    assert cfg.geometry.obstacle_min_m == 0.05 and (cfg.splits.n_val, cfg.splits.n_test) == (50, 50)
    with pytest.raises(ValueError, match="above the robot top"):
        load_data_config("configs/data_v0.toml", ["camera.height_m=[0.5, 1.2]"])
    with pytest.raises(ValueError):
        load_data_config("configs/data_v0.toml", ["camera.nope=1"])
    with pytest.raises(ValueError):
        load_data_config("configs/data_v0.toml", ["camera.height_m=[0.5]"])


def test_splits(tmp_path):
    ids = [f"{i:04d}_x" for i in range(1000)]
    s = make_splits(ids, 50, 50, seed=0)
    assert [len(s[k]) for k in ("train", "val", "test")] == [900, 50, 50]
    assert set(s["train"]) | set(s["val"]) | set(s["test"]) == set(ids)
    assert make_splits(list(reversed(ids)), 50, 50, seed=0) == s  # order-independent
    assert make_splits(ids, 50, 50, seed=1) != s
    write_splits(tmp_path / "s.json", s)
    m = load_splits(tmp_path / "s.json")
    assert len(m) == 1000 and m[s["test"][0]] == "test"


def test_repo_split_file():
    m = load_splits("configs/interiorgs_splits.json")
    assert len(m) == 1000 and sum(v == "val" for v in m.values()) == 50 and sum(v == "test" for v in m.values()) == 50


def test_below_floor_reads_as_floor(view):
    """A reflection: depth reaching below the floor plane is floor by default, BELOW if asked."""
    cam, K, T, depth = view
    d = depth.copy()
    d[-40:] *= 1.5  # bottom rows look through a "mirror" floor
    on = G.classify_pixels(d, K, T)["classes"]
    off = G.classify_pixels(d, K, T, below_is_floor=False)["classes"]
    floor_rows = G.classify_pixels(depth, K, T)["classes"][-40:] == G.FLOOR
    assert (on[-40:][floor_rows] == G.FLOOR).all()
    assert (off[-40:][floor_rows] == G.BELOW).mean() > 0.9


def test_overrule_depth_noise(view):
    """Open floor that depth noise lifts 10 cm (an 'obstacle') is restored as visible floor when
    a trusted obstacle map says the space is free along the whole ray; the real box is not."""
    cam, K, T, depth = view
    grid = G.Grid(res=0.02, forward=6.0, side=3.0)
    lo, hi = BOX
    ctr = grid.centres()
    box_cells = (ctr[..., 0] > lo[0]) & (ctr[..., 0] < hi[0]) & (ctr[..., 1] > lo[1]) & (ctr[..., 1] < hi[1])
    noisy = depth.copy()
    # Bottom-left image patch (open floor, about 1.5 m ahead): pull the depth in so the points
    # sit 10 cm above the floor.
    rows, cols = slice(cam.height - 60, cam.height - 30), slice(20, 60)
    px0 = G.classify_pixels(depth, K, T)
    cam_h = float(px0["T_robot_cam"][2, 3])
    noisy[rows, cols] = depth[rows, cols] * (cam_h - 0.10) / cam_h
    px = G.classify_pixels(noisy, K, T)
    assert (px["classes"][rows, cols] == G.OBSTACLE).all()
    noise = G.overrule_obstacle_noise(px, box_cells, grid, cam_h)
    assert noise[rows, cols].all()
    assert not (noise & (px0["classes"] == G.OBSTACLE)).any()  # real box pixels stay obstacles
    plain = G.visible_floor(px["classes"], noisy, K, px["T_robot_cam"], grid)
    fixed = G.visible_floor(px["classes"], noisy, K, px["T_robot_cam"], grid, sees_floor=noise)
    truth = G.visible_floor(px0["classes"], depth, K, px0["T_robot_cam"], grid)
    assert (truth & ~plain).sum() > 50  # the noise hides floor ...
    assert not (truth & ~fixed).any()   # ... the overrule restores all of it
    # ... and adds nothing hidden. Exact visibility: the segment from the camera to the cell's
    # floor point misses the box. (The depth-only test also misses far cells, where one pixel
    # spans more floor than its 5 cm tolerance; the overrule may add those.) The box is shrunk
    # by 3 cm sideways for this check: a cell whose centre is hidden by a hair can still be seen
    # through the pixel it rounds to.
    ctr3 = np.concatenate([ctr, np.zeros(ctr.shape[:2] + (1,))], -1)
    o = np.array([0.0, 0.0, cam_h])
    dvec = ctr3 - o
    slo, shi = lo + [0.03, 0.03, 0.0], hi - [0.03, 0.03, 0.0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (slo - o) / dvec, (shi - o) / dvec
        tmin, tmax = np.minimum(t1, t2).max(-1), np.maximum(t1, t2).min(-1)
    hidden = (tmax >= tmin) & (tmin < 1.0) & (tmax > 0)
    assert not (fixed & hidden & ~box_cells).any()

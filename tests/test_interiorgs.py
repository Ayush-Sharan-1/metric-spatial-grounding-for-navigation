"""InteriorGS code on synthetic inputs (CPU): splat decoding, rendering, scene geometry, camera."""

import json
import math

import numpy as np
import pytest
from PIL import Image

torch = pytest.importorskip("torch")

from msg_data.dataset import intrinsics_from_hfov  # noqa: E402
from msg_data.interiorgs.capture import CameraSpec, camera_pose  # noqa: E402
from msg_data.interiorgs.render import SH_C0, render, to_device  # noqa: E402
from msg_data.interiorgs.scene import Scene, look_rotation, points_in_polygon, structure_depth  # noqa: E402
from msg_data.interiorgs.splat import decode  # noqa: E402

# ------------------------------------------------------------------ splat encoder (test side)


def _q(x, bits):
    return np.round(np.clip(x, 0, 1) * ((1 << bits) - 1)).astype(np.uint32)


def _pack_rotation(q_wxyz):
    out = np.zeros(len(q_wxyz), np.uint32)
    norm = math.sqrt(2) * 0.5
    for i, q in enumerate(q_wxyz):
        q = q / np.linalg.norm(q)
        k = int(np.argmax(np.abs(q)))
        if q[k] < 0:
            q = -q
        rest = np.delete(q, k)
        v = _q(rest / norm * 0.5 + 0.5, 10)
        out[i] = (k << 30) | (v[0] << 20) | (v[1] << 10) | v[2]
    return out


def write_compressed_ply(path, xyz, log_scale, colour, opacity, sh_rest):
    """Inverse of ``splat.decode`` (SuperSplat layout), for tests."""
    n = len(xyz)
    nch = -(-n // 256)
    chunk_fields = ["min_x", "min_y", "min_z", "max_x", "max_y", "max_z", "min_scale_x", "min_scale_y", "min_scale_z",
                    "max_scale_x", "max_scale_y", "max_scale_z", "min_r", "min_g", "min_b", "max_r", "max_g", "max_b"]
    chunks = np.zeros(nch, dtype=[(f, "<f4") for f in chunk_fields])
    pp, ps, pc = (np.zeros(n, np.uint32) for _ in range(3))
    for c in range(nch):
        s = slice(c * 256, min(n, (c + 1) * 256))
        for arr, names, bits, packed in ((xyz, "xyz", (11, 10, 11), pp), (log_scale, "scale_xyz", (11, 10, 11), ps)):
            lo, hi = arr[s].min(0), arr[s].max(0)
            hi = np.where(hi > lo, hi, lo + 1e-6)
            pre = "" if names == "xyz" else "scale_"
            for j, a in enumerate("xyz"):
                chunks[c][f"min_{pre}{a}"], chunks[c][f"max_{pre}{a}"] = lo[j], hi[j]
            t = (arr[s] - lo) / (hi - lo)
            packed[s] = (_q(t[:, 0], bits[0]) << 21) | (_q(t[:, 1], bits[1]) << 11) | _q(t[:, 2], bits[2])
        lo, hi = colour[s].min(0), colour[s].max(0)
        hi = np.where(hi > lo, hi, lo + 1e-6)
        for j, a in enumerate("rgb"):
            chunks[c][f"min_{a}"], chunks[c][f"max_{a}"] = lo[j], hi[j]
        t = (colour[s] - lo) / (hi - lo)
        pc[s] = (_q(t[:, 0], 8) << 24) | (_q(t[:, 1], 8) << 16) | (_q(t[:, 2], 8) << 8) | _q(opacity[s], 8)
    vert = np.zeros(n, dtype=[("packed_position", "<u4"), ("packed_rotation", "<u4"), ("packed_scale", "<u4"), ("packed_color", "<u4")])
    vert["packed_position"], vert["packed_scale"], vert["packed_color"] = pp, ps, pc
    vert["packed_rotation"] = _pack_rotation(sh_rest["quat"])
    rest = sh_rest["rest"].transpose(0, 2, 1).reshape(n, 45)  # channel-major
    sh = np.zeros(n, dtype=[(f"f_rest_{i}", "u1") for i in range(45)])
    u8 = np.clip(np.round((rest / 8.0 + 0.5) * 256 - 0.5), 0, 255).astype(np.uint8)
    for i in range(45):
        sh[f"f_rest_{i}"] = u8[:, i]
    header = ["ply", "format binary_little_endian 1.0", f"element chunk {nch}"]
    header += [f"property float {f}" for f in chunk_fields]
    header += [f"element vertex {n}"] + [f"property uint {f}" for f in vert.dtype.names]
    header += [f"element sh {n}"] + [f"property uchar f_rest_{i}" for i in range(45)] + ["end_header"]
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode())
        f.write(chunks.tobytes() + vert.tobytes() + sh.tobytes())


def test_decode_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    n = 600  # three chunks, the last partial
    xyz = rng.uniform(-5, 5, (n, 3)).astype(np.float32)
    log_scale = rng.uniform(-6, -1, (n, 3)).astype(np.float32)
    colour = rng.uniform(0, 1, (n, 3)).astype(np.float32)
    opacity = rng.uniform(0, 1, n).astype(np.float32)
    quat = rng.normal(size=(n, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    rest = rng.uniform(-1, 1, (n, 15, 3)).astype(np.float32)
    write_compressed_ply(tmp_path / "s.ply", xyz, log_scale, colour, opacity, {"quat": quat, "rest": rest})
    g = decode(tmp_path / "s.ply")
    assert np.abs(g["xyz"] - xyz).max() < 10 / 1023 * 1.01  # 10-bit y over a 10 m span is the coarsest
    assert np.abs(np.log(g["scale"]) - log_scale).max() < 5 / 1023 * 1.01
    assert np.abs(g["sh"][:, 0] * SH_C0 + 0.5 - colour).max() < 1 / 255 * 1.01
    assert np.abs(g["opacity"] - opacity).max() < 0.5 / 255 * 1.01
    dot = np.abs((g["quat"] * quat).sum(1))  # q and -q are the same rotation
    assert dot.min() > 0.999
    assert np.abs(g["sh"][:, 1:] - rest).max() < 8 / 256


# ---------------------------------------------------------------------------------- render


def _gaussians(xyz, scale, colour, opacity=1.0):
    n = len(xyz)
    sh = np.zeros((n, 16, 3), np.float32)
    sh[:, 0] = (np.asarray(colour, np.float32) - 0.5) / SH_C0
    quat = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))
    return to_device({"xyz": np.asarray(xyz, np.float32), "scale": np.asarray(scale, np.float32), "quat": quat,
                      "opacity": np.full(n, opacity, np.float32), "sh": sh}, "cpu")


def test_render_single_gaussian_lands_on_its_pixel():
    W, H = 64, 48
    K = intrinsics_from_hfov(W, H, 60)
    R_cw, C = look_rotation(0.0, 0.0), np.array([0.0, 0.0, 1.0])
    p = np.array([3.0, 0.4, 1.3])  # 3 m ahead, 0.4 m to the left, 0.3 m up
    pc = R_cw @ (p - C)
    u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
    out = render(_gaussians([p], [[0.01] * 3], [[1, 0, 0]]), R_cw, C, K, W, H)
    a = out["alpha"]
    r, c = np.unravel_index(np.argmax(a), a.shape)
    assert abs(c - u) <= 0.5 and abs(r - v) <= 0.5
    assert out["depth_median"][r, c] == pytest.approx(pc[2], abs=1e-4)
    assert out["rgb"][r, c, 0] > 0.9 and out["rgb"][r, c, 1:].max() < 0.05
    assert np.isnan(out["depth_median"][0, 0]) and a[0, 0] == 0


def test_render_floor_depth_is_exact():
    """A dense opaque floor of small Gaussians at z = 0 renders the analytic floor depth.

    64 x 48 pixels over 6 deg has the angular resolution of a 640 x 480, 60 deg view (at
    coarser resolution the 0.3 px low-pass makes the nearer neighbour row win, biasing the
    median depth towards the camera)."""
    W, H = 64, 48
    K = intrinsics_from_hfov(W, H, 6.0)
    R_cw, C = look_rotation(0.3, math.radians(-30)), np.array([0.0, 0.0, 1.2])
    centre = C + R_cw[2] * (C[2] / -R_cw[2, 2])  # where the optical axis meets the floor
    gx, gy = np.meshgrid(np.arange(-0.4, 0.4, 0.004), np.arange(-0.4, 0.4, 0.004))
    xyz = np.stack([gx.ravel() + centre[0], gy.ravel() + centre[1], np.zeros(gx.size)], 1)
    g = _gaussians(xyz, np.tile([0.004, 0.004, 1e-5], (len(xyz), 1)), np.full((len(xyz), 3), 0.5))
    out = render(g, R_cw, C, K, W, H)
    # Analytic: the ray parameter (= z-depth) where the ray reaches z = 0.
    v, u = np.mgrid[0:H, 0:W]
    rays = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones((H, W))], -1) @ R_cw
    t = -C[2] / rays[..., 2]
    err = out["depth_median"] - t
    print(f"\nfloor depth error: median {1000 * np.median(np.abs(err)):.2f} mm, max {1000 * np.abs(err).max():.2f} mm "
          f"(depth {t.min():.2f}-{t.max():.2f} m)")
    # Both depths are blends of Gaussian-centre depths, and the median stops at the first
    # (nearer) neighbours: a flat surface reads closer by about the Gaussian size (4 mm here).
    sigma = 0.004
    assert np.all(err < 0.5 * sigma) and np.all(err > -3 * sigma)
    assert np.median(err) < 0
    assert np.abs(out["depth_expected"] - t).max() < 3 * sigma
    assert out["alpha"].min() > 0.99


def test_render_rejects_odd_sizes():
    with pytest.raises(ValueError):
        render(_gaussians([[1, 0, 0]], [[0.1] * 3], [[1, 1, 1]]), np.eye(3), np.zeros(3), intrinsics_from_hfov(50, 40, 60), 50, 40)


# ----------------------------------------------------------------------------------- scene


def _write_scene(root, sid="s"):
    """A 6 m x 4 m room (x in [0, 6], y in [0, 4]) with walls of 0.2 m thickness on the room
    outline, a door in the x = 6 wall, a 1 m x 1 m obstacle, and empty 'free' ground outside the
    building (as the real occupancy maps have)."""
    d = root / sid
    d.mkdir(parents=True)
    s = 0.05
    lower, upper = (-2.0, -2.0), (8.0, 6.0)
    H, W = int((upper[1] - lower[1]) / s), int((upper[0] - lower[0]) / s)
    occ = np.full((H, W), 255, np.uint8)
    rr, cc = np.mgrid[0:H, 0:W]
    x, y = upper[0] - cc * s, lower[1] + rr * s
    room = (x > 0.1) & (x < 5.9) & (y > 0.1) & (y < 3.9)
    occ[(~room) & (x > -0.1) & (x < 6.1) & (y > -0.1) & (y < 4.1)] = 0  # walls
    occ[(x > 4.0) & (x < 5.0) & (y > 1.5) & (y < 2.5)] = 0  # obstacle
    Image.fromarray(occ).save(d / "occupancy.png")
    (d / "occupancy.json").write_text(json.dumps({"scale": s, "lower": [lower[0], lower[1], 0.1], "upper": [upper[0], upper[1], 1.0]}))
    walls = [[[0, 0], [6, 0]], [[6, 0], [6, 4]], [[6, 4], [0, 4]], [[0, 4], [0, 2], [0, 0]]]  # last one a polyline
    (d / "structure.json").write_text(json.dumps({
        "rooms": [{"profile": [[0, 0], [6, 0], [6, 4], [0, 4]]}],
        "walls": [{"location": w, "thickness": 0.2, "height": 2.8} for w in walls],
        "holes": [{"type": "DOOR", "thickness": 0.2, "profile": [[6, 3.0, 0], [6, 3.8, 0], [6, 3.8, 2.0], [6, 3.0, 2.0]]}]}))
    (d / "labels.json").write_text("[]")
    return Scene(sid, root)


def test_pixel_world_mapping_matches_visualize_meta(tmp_path):
    sc = _write_scene(tmp_path)
    o = sc.occupancy_meta
    xy = np.array([[1.25, 3.5], [-1.0, 0.0]])
    rc = sc.world_to_pixel(xy)
    # visualize_meta.py: x_img = (-x + upper.x) / scale, y_img = (y - lower.y) / scale
    assert np.allclose(rc[:, 1], (-xy[:, 0] + o["upper"][0]) / o["scale"])
    assert np.allclose(rc[:, 0], (xy[:, 1] - o["lower"][1]) / o["scale"])
    assert np.allclose(sc.pixel_to_world(rc), xy)


def test_points_in_polygon():
    sq = np.array([[0, 0], [2, 0], [2, 2], [0, 2]], float)
    assert points_in_polygon(np.array([[1, 1], [3, 1], [-0.1, 1], [1.9, 1.9]]), sq).tolist() == [True, False, False, True]


def test_free_space_is_inside_rooms_and_spots_face_open_space(tmp_path):
    sc = _write_scene(tmp_path)
    assert (sc.occupancy == 255).sum() > sc.free.sum() > 0  # the outside ground is not free
    spots = sc.sample_spots(6, np.random.default_rng(0), clearance_m=0.5, min_spacing_m=1.0)
    assert len(spots) >= 3
    for xy, yaw, run in spots:
        assert 0.5 <= xy[0] <= 5.5 and 0.5 <= xy[1] <= 3.5
        assert not (3.4 < xy[0] < 5.6 and 0.9 < xy[1] < 3.1)  # clear of the obstacle
        assert run == pytest.approx(max(sc.free_run(xy, y) for y in np.linspace(0, 2 * np.pi, 72, endpoint=False)))
    assert sc.free_run(np.array([1.0, 1.0]), 0.0) == pytest.approx(4.85, abs=0.06)  # +x to the wall face at 5.9


def test_wall_segments_split_polylines(tmp_path):
    assert len(_write_scene(tmp_path).wall_segments()) == 5


def test_structure_depth_walls_floor_and_holes(tmp_path):
    sc = _write_scene(tmp_path)
    W, H = 64, 48
    K = intrinsics_from_hfov(W, H, 60)
    C = np.array([2.0, 2.0, 1.2])
    s = structure_depth(sc, K, W, H, look_rotation(0.0, 0.0), C)  # facing +x, level
    # Centre pixel row: the wall face at x = 6 - 0.1 is 3.9 m ahead.
    assert s["kind"][H // 2 - 1, W // 2] == 1
    assert s["depth"][H // 2 - 1, W // 2] == pytest.approx(3.9, abs=1e-6)
    # Bottom rows see the floor first: z-depth = 1.2 / (downward slope of the ray).
    r = H - 1
    t = 1.2 / ((r - K[1, 2]) / K[1, 1])
    assert s["kind"][r, W // 2] == 0 and s["depth"][r, W // 2] == pytest.approx(t, rel=1e-6)
    # The door (y in [3.0, 3.8], i.e. to the left of the camera) is marked.
    rows, cols = np.nonzero(s["in_hole"])
    assert len(rows) and cols.max() < W // 2
    # Looking down at -90 deg pitch from 1.2 m: the floor is 1.2 m away everywhere.
    s = structure_depth(sc, K, W, H, look_rotation(0.0, -math.pi / 2 + 1e-9), C)
    assert np.allclose(s["depth"][H // 2 - 1: H // 2 + 1, W // 2 - 1: W // 2 + 1], 1.2, atol=1e-3)


# ---------------------------------------------------------------------------------- camera


def test_camera_pose_conventions():
    R = look_rotation(math.pi / 2, math.radians(-20))
    assert np.allclose(R @ R.T, np.eye(3)) and np.linalg.det(R) == pytest.approx(1.0)
    cam = CameraSpec()
    R_cw, C, T = camera_pose([1.0, 2.0], math.pi / 2, cam)
    fwd, down, right = T[:3, :3] @ [0, 0, 1], T[:3, :3] @ [0, 1, 0], T[:3, :3] @ [1, 0, 0]
    assert fwd[1] > 0.9 and fwd[2] == pytest.approx(-math.sin(math.radians(20)))  # facing +y, tilted down
    assert down[2] < -0.9 and right[0] > 0.99  # image down ~ world down; image right = +x when facing +y
    assert np.allclose(T[:3, 3], [1.0, 2.0, 1.2]) and np.allclose(R_cw, T[:3, :3].T)


def test_wall_flag(tmp_path):
    """Two rooms side by side (x 0-4 and 4-8), a wall along x = 4 (20 cm thick)."""
    from msg_data.interiorgs.scene import Scene, segment_crosses
    sc = Scene("fake", root=tmp_path)
    sc.__dict__["structure"] = {
        "rooms": [{"profile": [[0, 0, 0], [3.9, 0, 0], [3.9, 4, 0], [0, 4, 0]]},
                  {"profile": [[4.1, 0, 0], [8, 0, 0], [8, 4, 0], [4.1, 4, 0]]}],
        "walls": [{"location": [[4, 0, 0], [4, 4, 0]], "thickness": 0.2, "height": 2.5}]}
    assert segment_crosses([3, 2], [5, 2], sc.wall_segments())
    assert not segment_crosses([3, 2], [3.95, 2], sc.wall_segments())
    assert sc.wall_flag([2.0, 2.0], [3.0, 2.0]) is None            # a sofa: same room
    assert sc.wall_flag([3.9, 2.0], [4.03, 2.0]) is None           # spot inside the wall itself
    assert sc.wall_flag([3.5, 2.0], [4.6, 2.0]) == "trace crosses a wall"  # furniture against the wall
    assert sc.wall_flag([2.0, 2.0], [2.0, 5.0]) == "spot outside the rooms"

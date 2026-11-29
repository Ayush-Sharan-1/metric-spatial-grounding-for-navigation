"""Waypoint labels (A + D + G) on the analytic scene of test_geometry: the floor and one box
(x 2.5-3.0 m, y -0.3-0.4 m, 0.6 m tall), camera 0.8 m high, 30 deg down, 70 deg FOV."""

import numpy as np
import pytest

from msg_data import geometry as G
from msg_data.data_config import load_data_config
from msg_data.labels import LabelGeometry, Prompt, make_view_prompts
from test_geometry import BOX, view  # noqa: F401  (fixture)


@pytest.fixture
def geo(view):  # noqa: F811
    cam, K, T, depth = view
    grid = G.Grid(0.02, 6.0, 3.0)
    px = G.classify_pixels(depth, K, T)
    ctr = grid.centres()
    lo, hi = BOX
    obstacle = (ctr[..., 0] > lo[0]) & (ctr[..., 0] < hi[0]) & (ctr[..., 1] > lo[1]) & (ctr[..., 1] < hi[1])
    visible = G.visible_floor(px["classes"], depth, K, px["T_robot_cam"], grid)
    return LabelGeometry(grid, visible & ~obstacle, visible, obstacle, G.clearance(obstacle, grid), px["classes"],
                         px["points_robot"], K, px["T_robot_cam"], cam.width, cam.height)


def test_text_and_nominal():
    assert Prompt("A1", 1.5).text() == "Place a waypoint 1.5 m ahead."
    assert Prompt("A2", 2.0, side_cm=-40, phrasing=1).text() == "Put a waypoint 2 m forward and 40 cm to your right."
    p = Prompt("A3", 2.0, angle_deg=30, clearance_cm=20)
    assert p.text() == "Place a waypoint 2 m ahead, 30° to your left. Keep 20 cm from all obstacles."
    assert np.allclose(p.nominal_xy(), [2 * np.cos(np.radians(30)), 2 * np.sin(np.radians(30))])  # polar
    assert p.named_distance() == pytest.approx(2.0)
    assert np.allclose(Prompt("A2", 2.0, side_cm=-40).nominal_xy(), [2.0, -0.4])


def test_free_spot_is_its_own_label(geo):
    o = geo.label(Prompt("A1", 1.5), 0.1, 0.1)
    assert o["type"] == "point" and o["moved_m"] == 0.0 and o["xy"] == [1.5, 0.0]
    u, v = o["px"]
    assert abs(u - (geo.width - 1) / 2) < 1e-6  # straight ahead projects to the image's centre column


def test_blocked_spot_moves_or_refuses(geo):
    # 2.6 m ahead is inside the box, whose top the camera sees: blocked, not hidden.
    o = geo.label(Prompt("A1", 2.6), 0.1, 0.1)  # tolerance 26 cm; free floor starts at 2.5 m
    assert o["type"] == "point" and 0.1 < o["moved_m"] <= 0.26 and o["xy"][0] < 2.5
    # Asking for 20 cm of clearance pushes the nearest valid point to 2.3 m: 30 cm away, beyond tolerance.
    o = geo.label(Prompt("A1", 2.6, clearance_cm=20), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "no_valid_waypoint"


def test_clearance_moves_label_within_tolerance(geo):
    # 2.4 m ahead is 10 cm in front of the box: 20 cm clearance needs x <= 2.3 (10 cm move, tolerance 24 cm).
    o = geo.label(Prompt("A1", 2.4, clearance_cm=20), 0.1, 0.1)
    assert o["type"] == "point" and o["moved_m"] == pytest.approx(0.1, abs=0.03)
    assert o["max_clearance_m"] >= 0.2


def test_not_visible(geo):
    # Free floor behind the box, hidden from the camera.
    o = geo.label(Prompt("A1", 3.3), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "not_visible"
    # Too close: below the bottom edge of the image.
    o = geo.label(Prompt("A1", 0.5), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "not_visible" and "outside" in o["why"]
    # Far to the side: outside the image. (With the camera tilted down, 45 deg at 1 m is still in
    # the bottom corner of the image.)
    o = geo.label(Prompt("A2", 1.0, side_cm=-250), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "not_visible"


def test_view_prompts_mix(geo):
    cfg = load_data_config("configs/data_v0.toml").labels
    cfg.prompts_per_view = 40
    cfg.distance_m = [0.8, 3.0]
    rows = make_view_prompts(geo, cfg, np.random.default_rng(0))
    assert len(rows) == 40 and len({p.text() for p, _, _ in rows}) == 40
    for p, o, tags in rows:
        assert 0.8 - 1e-9 <= p.named_distance() <= 3.0 + 1e-9
        assert o == geo.label(p, cfg.tolerance_frac, cfg.tolerance_min_m)  # outcomes are reproducible
        if o["type"] == "point":
            assert np.hypot(o["xy"][0] - p.nominal_xy()[0], o["xy"][1] - p.nominal_xy()[1]) <= o["tolerance_m"] + 1e-9
            r, c = geo.grid.cell_of(np.array(o["xy"]))
            assert geo.valid(p.clearance_m())[r, c]
    pairs = {}
    for p, o, tags in rows:
        if "near_miss" in tags:
            pairs.setdefault(tags["near_miss"], {})[tags["role"]] = (p, o)
    for pair in pairs.values():
        (pn, on), (pp, op) = pair["negative"], pair["positive"]
        assert pn.nominal_xy().tolist() == pp.nominal_xy().tolist() and pn.clearance_cm == pp.clearance_cm + 5
        assert on["reason"] == "no_valid_waypoint" and op["type"] == "point"


def test_bottom_edge_is_the_robot(view):  # noqa: F811
    """0.7 m ahead with 40 cm clearance: the circle reaches below the bottom of the image (the
    nearest visible floor is about 0.51 m away). That floor is the robot's own zone, so the spot
    is valid; treated as unseen, the circle is more than 5% unseen within the tolerance, while
    obstacles allow it: "not visible"."""
    cam, K, T, depth = view
    grid = G.Grid(0.02, 6.0, 3.0)
    px = G.classify_pixels(depth, K, T)
    ctr = grid.centres()
    lo, hi = BOX
    obstacle = (ctr[..., 0] > lo[0]) & (ctr[..., 0] < hi[0]) & (ctr[..., 1] > lo[1]) & (ctr[..., 1] < hi[1])
    visible = G.visible_floor(px["classes"], depth, K, px["T_robot_cam"], grid)
    args = (grid, visible & ~obstacle, visible, obstacle, G.clearance(obstacle, grid), px["classes"],
            px["points_robot"], K, px["T_robot_cam"], cam.width, cam.height)
    p = Prompt("A1", 0.7, clearance_cm=40)
    on = LabelGeometry(*args).label(p, 0.1, 0.1)
    off = LabelGeometry(*args, bottom_edge_free=False).label(p, 0.1, 0.1)
    assert on["type"] == "point" and on["moved_m"] == 0.0
    assert off["type"] == "refusal" and off["reason"] == "not_visible" and "unseen" in off["why"]
    geo = LabelGeometry(*args)
    assert geo.robot_zone.any() and not (geo.robot_zone & visible).any()
    # The sides are not the robot: far to the side, the image edge still counts as unseen.
    # 1.5 m ahead, 110 cm left: the spot is in view and clear of obstacles, but a 40 cm circle
    # crosses the left edge: more than 5% unseen -> not visible (at 100 cm, within 5%: a point).
    side = geo.label(Prompt("A2", 1.5, side_cm=110, clearance_cm=40), 0.1, 0.1)
    assert side["type"] == "refusal" and side["reason"] == "not_visible" and "unseen" in side["why"]
    assert geo.label(Prompt("A2", 1.5, side_cm=100, clearance_cm=40), 0.1, 0.1)["type"] == "point"


def test_unseen_share_limit(geo):
    """A clearance circle may be up to 5% unseen (by area); beyond that the cell is not valid."""
    c = 0.3
    frac = geo.unseen_frac(c)
    clear = geo.clear(c)
    valid = geo.valid(c)
    assert (frac[clear & ~geo.unseen] >= 0).all() and frac.max() <= 1.0 + 1e-9
    some = clear & (frac > 0.005) & (frac <= 0.05)
    many = clear & (frac > 0.05)
    assert some.any() and many.any()
    assert valid[some].all() and not valid[many].any()
    # Deep inside visible floor, nothing is unseen.
    r, cc = geo.grid.cell_of(np.array([1.5, 0.0]))
    assert frac[r, cc] == pytest.approx(0.0, abs=1e-9)


def test_view_without_obstacles(geo):
    """No obstacle in the grid: clearance is unbounded, recorded as None, and no near-miss pair
    can be made (any clearance is available)."""
    geo = LabelGeometry(geo.grid, geo.visible.copy(), geo.visible, np.zeros_like(geo.obstacle),
                        G.clearance(np.zeros_like(geo.obstacle), geo.grid), geo.classes, geo.points_robot, geo.K,
                        geo.T_robot_cam, geo.width, geo.height)
    cfg = load_data_config("configs/data_v0.toml").labels
    rows = make_view_prompts(geo, cfg, np.random.default_rng(0))
    assert rows and not any("near_miss" in tags for _, _, tags in rows)
    assert all(o.get("max_clearance_m") is None for _, o, _ in rows if o["type"] == "point")


def test_deep_obstacle_seen_from_its_front(geo):
    """A spot 40 cm inside the box: the camera sees the box's front 40 cm before the spot (over
    the 30 cm radius), but the floor from there to the spot is all box, so the spot is seen as
    occupied (no valid waypoint), not hidden."""
    o = geo.label(Prompt("A1", 2.9), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "no_valid_waypoint"
    assert o["trace_from"][0] == pytest.approx(2.5, abs=0.02)


def test_other_obstacle_in_front_hides_the_spot(geo):
    """An occupied spot behind the box with open floor between: hidden (not visible)."""
    ctr = geo.grid.centres()
    extra = (ctr[..., 0] > 3.4) & (ctr[..., 0] < 3.6) & (np.abs(ctr[..., 1]) < 0.2)  # not in the depth image
    ob = geo.obstacle | extra
    g2 = LabelGeometry(geo.grid, geo.visible & ~ob, geo.visible, ob, G.clearance(ob, geo.grid), geo.classes,
                       geo.points_robot, geo.K, geo.T_robot_cam, geo.width, geo.height)
    o = g2.label(Prompt("A1", 3.5), 0.1, 0.1)
    assert o["type"] == "refusal" and o["reason"] == "not_visible" and o["why"] == "occupied, obstacle not in view"

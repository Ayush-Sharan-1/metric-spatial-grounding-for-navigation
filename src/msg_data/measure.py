"""Auxiliary measuring questions (prompt type F): text answers in metres, from the same
per-view geometry as the waypoint labels (``LabelGeometry``).

One structure for all kinds (user decision, 2026-11-29): every question measures from the robot,
at a marked point, or between two marked points; nothing refers to named objects (InteriorGS's
object names and boxes are sometimes wrong). Kinds:

- ``clearance``: "How far is this point <point> from the nearest obstacle?" A free, visible
  floor point; answer = its clearance. Only if at most ``max_unseen_frac`` of the circle out to
  that obstacle is unseen (as for waypoint clearances), so the obstacle is in view.
- ``distance``: "How far from you is this point <point>?" A free, visible floor point; answer =
  its floor distance from the robot (the point on the floor below the camera).
- ``free_ahead``: "How far ahead is the floor free?" Straight ahead from the robot to the first
  obstacle cell; only if the floor up to it is seen (the robot's own zone counts as seen) and
  the obstacle covering that cell is in view.
- ``point_gap``: "How far apart are <point> and <point2>?" Two free, visible floor points
  (0.3-4 m apart, at least 40 px apart in the image); each is, with probability one half, a
  point right beside an obstacle (clearance at most 15 cm), so many pairs sit at the bases of
  furniture. Answer = their floor distance.

Answers are rounded to centimetres and written as ``"0.85 m"`` (``msg_model.formatting``).
"""

from __future__ import annotations

import numpy as np

from .labels import LabelGeometry

TEMPLATES = {
    "clearance": ["How far is this point <point> from the nearest obstacle?",
                  "What is the distance from <point> to the closest obstacle?",
                  "How much clearance does the floor point <point> have?"],
    "distance": ["How far from you is this point <point>?",
                 "What is the floor distance from you to <point>?",
                 "How far away is the spot <point>?"],
    "free_ahead": ["How far ahead is the floor free?",
                   "How far can you go straight ahead before reaching an obstacle?",
                   "What is the free distance straight ahead?"],
    "point_gap": ["How far apart are <point> and <point2>?",
                  "What is the floor distance between <point> and <point2>?",
                  "How far is <point> from <point2>?"],
}


def fmt_answer(value_m: float) -> float:
    return round(float(value_m), 2)


# ------------------------------------------------------------------------- questions


def free_ahead(geo: LabelGeometry, max_m: float = 8.0):
    """Distance straight ahead (y = 0) to the first obstacle cell, or None if the floor before it
    is not seen or the obstacle is not in view."""
    res = geo.grid.res
    for x in np.arange(res / 2, max_m, res / 2):
        rc = geo.grid.cell_of(np.array([x, 0.0]))
        if rc[0] < 0:
            return None
        r, c = int(rc[0]), int(rc[1])
        if geo.obstacle[r, c]:
            uv = geo.project(np.array([x, 0.0]))
            if uv is None or not geo._obstacle_covering_seen(np.array([x, 0.0]), uv)[0]:
                return None
            return float(r * res)  # the obstacle cell's near edge
        if not (geo.visible[r, c] or geo.robot_zone[r, c]):
            return None
    return None


def sample_free_point(geo: LabelGeometry, rng, d_range=(0.3, 6.0), max_clearance_m: float | None = None):
    """A random free, visible floor cell centre within ``d_range`` of the robot (optionally with
    clearance at most ``max_clearance_m``): ``(xy, (r, c), uv)``, or None."""
    ctr = geo.grid.centres()
    d = np.hypot(ctr[..., 0], ctr[..., 1])
    ok = geo.free & (d >= d_range[0]) & (d <= d_range[1])
    if max_clearance_m is not None:
        ok &= geo.clearance <= max_clearance_m
    idx = np.argwhere(ok)
    if len(idx) == 0:
        return None
    r, c = idx[rng.integers(len(idx))]
    xy = ctr[r, c]
    uv = geo.project(xy)
    return None if uv is None else (xy, (r, c), uv)


def make_question(kind: str, geo: LabelGeometry, rng, max_clearance_m: float = 2.0):
    """One question of ``kind`` for a view, or None if the view cannot supply it. Returns
    ``(text, value_m, anchor or None, details)``; ``anchor`` is ``{"px": [u, v]}`` (plus
    ``"px2"`` for two marked points)."""
    phr = int(rng.integers(3))
    if kind == "clearance":
        for _ in range(30):
            s = sample_free_point(geo, rng)
            if s is None:
                return None
            xy, (r, c), uv = s
            cl = float(geo.clearance[r, c])
            if not np.isfinite(cl) or cl > max_clearance_m or cl < 0.05:
                continue
            if geo.unseen_frac(round(cl, 2))[r, c] > geo.max_unseen_frac:
                continue
            return TEMPLATES["clearance"][phr], cl, {"px": list(uv)}, {"xy": xy.tolist()}
        return None
    if kind == "distance":
        s = sample_free_point(geo, rng)
        if s is None:
            return None
        xy, _, uv = s
        return TEMPLATES["distance"][phr], float(np.hypot(*xy)), {"px": list(uv)}, {"xy": xy.tolist()}
    if kind == "free_ahead":
        d = free_ahead(geo)
        if d is None or d < 0.3:
            return None
        return TEMPLATES["free_ahead"][phr], d, None, {}
    if kind == "point_gap":
        for _ in range(30):
            pts = [sample_free_point(geo, rng, max_clearance_m=0.15 if rng.random() < 0.5 else None) for _ in range(2)]
            if any(p is None for p in pts):
                continue
            (xa, _, ua), (xb, _, ub) = pts
            gap = float(np.linalg.norm(xa - xb))
            if not 0.3 <= gap <= 4.0 or np.hypot(ua[0] - ub[0], ua[1] - ub[1]) < 40:
                continue
            return TEMPLATES["point_gap"][phr], gap, {"px": list(ua), "px2": list(ub)}, {"xy": xa.tolist(), "xy2": xb.tolist()}
        return None
    raise ValueError(kind)


FAMILIES = ("clearance", "distance", "free_ahead", "point_gap")


def view_questions(geo: LabelGeometry, rng, n: int = 2, counts: dict | None = None) -> list:
    """Up to ``n`` questions for a view, as ``(kind, text, value_m, anchor, details)``. Each goes
    to the kind furthest below its equal share in ``counts`` (running totals, updated in place;
    ties broken at random) among those the view can supply, so the scarce kind (free_ahead) is
    used whenever a view allows it. No repeated question text."""
    counts = {f: 0 for f in FAMILIES} if counts is None else counts
    out, seen = [], set()
    for _ in range(n):
        total = sum(counts.values()) + 1
        jitter = rng.random(len(FAMILIES)) * 1e-3
        order = sorted(range(len(FAMILIES)), key=lambda i: counts[FAMILIES[i]] - total / len(FAMILIES) + jitter[i])
        for fi in order:
            kind = FAMILIES[fi]
            q = make_question(kind, geo, rng)
            if q is not None and q[0] not in seen:
                out.append((kind, *q))
                seen.add(q[0])
                counts[kind] += 1
                break
    return out

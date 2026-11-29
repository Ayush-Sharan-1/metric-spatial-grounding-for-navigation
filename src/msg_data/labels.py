"""Waypoint labels for prompt types A (robot-relative) + D (global clearance) + G (refusals),
from per-view floor geometry (dataset-agnostic; see ``geometry`` and, for InteriorGS,
``interiorgs.view_geometry``). Rules: ``docs/DECISIONS.md`` (Phase 1) and the design doc.

Robot frame: x forward, y left, origin on the floor below the camera.

- A1 "X m ahead": the named spot is (X, 0).
- A2 "X m ahead and Y cm to the left/right": (X, +-Y).
- A3 "R m ahead, T deg to your left/right", polar: R from the robot, T off straight ahead.
- D "keep C cm from all obstacles": the waypoint needs clearance >= C (no obstacle within C),
  and at most ``max_unseen_frac`` (5%) of its clearance circle's area may be unseen floor. The
  robot's own zone (the floor between the robot and the bottom edge of the image) counts as seen:
  no clearance is needed from the robot itself. Without D, the waypoint only needs to be free,
  visible floor.
- Position tolerance: ``max(tol_min, tol_frac * named distance)``. Clearance is never relaxed.

Outcome for a prompt:

1. The named spot is outside the grid or the image -> "not_visible".
2. The spot is occupied (obstacle map). If the camera sees it or the obstacle covering it (the
   pixel over the spot shows a surface within ``covered_radius_m`` of the spot, horizontally)
   it is blocked -> go to 4; otherwise it is hidden behind something else -> "not_visible"
   (the camera cannot know).
3. The spot is free but not visible floor -> "not_visible".
4. If the spot itself is valid, it is the label. Otherwise the nearest valid cell centre within
   the tolerance. If there is none, but some point within the tolerance has the clearance from
   obstacles (its circle is just too unseen) -> "not_visible"; otherwise "no_valid_waypoint".
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import geometry as G

TEMPLATES = {
    "A1": ["Place a waypoint {d} ahead.", "Put a waypoint {d} in front of you.", "Mark the spot on the floor {d} ahead."],
    "A2": ["Place a waypoint {d} ahead and {s} to the {side}.", "Put a waypoint {d} forward and {s} to your {side}.",
           "Mark the spot on the floor {d} ahead, {s} to the {side}."],
    "A3": ["Place a waypoint {d} ahead, {a} to your {side}.", "Put a waypoint {d} away, {a} to the {side} of straight ahead.",
           "Mark the spot on the floor {d} from you, {a} to your {side}."],
}
CLEARANCE_TEMPLATES = ["Keep {c} from all obstacles.", "Stay at least {c} away from obstacles.",
                       "Keep a clearance of {c} from everything."]


def fmt_m(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".") + " m"


@dataclass
class Prompt:
    type: str  # "A1" | "A2" | "A3"
    distance_m: float  # A1/A2: metres ahead; A3: metres from the robot
    side_cm: int = 0  # A2: + left, - right
    angle_deg: int = 0  # A3: + left, - right
    clearance_cm: int | None = None
    phrasing: int = 0
    clearance_phrasing: int = 0

    def nominal_xy(self) -> np.ndarray:
        if self.type == "A1":
            return np.array([self.distance_m, 0.0])
        if self.type == "A2":
            return np.array([self.distance_m, self.side_cm / 100.0])
        a = math.radians(self.angle_deg)
        return np.array([self.distance_m * math.cos(a), self.distance_m * math.sin(a)])

    def named_distance(self) -> float:
        return float(np.hypot(*self.nominal_xy()))

    def clearance_m(self) -> float:
        return 0.0 if self.clearance_cm is None else self.clearance_cm / 100.0

    def text(self) -> str:
        t = TEMPLATES[self.type][self.phrasing]
        side = "left" if (self.side_cm or self.angle_deg) > 0 else "right"
        s = t.format(d=fmt_m(self.distance_m), s=f"{abs(self.side_cm)} cm", a=f"{abs(self.angle_deg)}°", side=side)
        if self.clearance_cm is not None:
            s += " " + CLEARANCE_TEMPLATES[self.clearance_phrasing].format(c=f"{self.clearance_cm} cm")
        return s

    def to_dict(self) -> dict:
        return {"type": self.type, "distance_m": self.distance_m, "side_cm": self.side_cm, "angle_deg": self.angle_deg,
                "clearance_cm": self.clearance_cm, "nominal_xy": [round(float(v), 4) for v in self.nominal_xy()]}


@dataclass
class LabelGeometry:
    """What labelling needs from one view (robot-frame grids from ``view_geometry``)."""

    grid: G.Grid
    free: np.ndarray
    visible: np.ndarray
    obstacle: np.ndarray
    clearance: np.ndarray
    classes: np.ndarray  # per pixel
    points_robot: np.ndarray  # per pixel
    K: np.ndarray
    T_robot_cam: np.ndarray
    width: int
    height: int
    covered_radius_m: float = 0.3
    trace_slack_m: float = 0.04
    bottom_edge_free: bool = True  # floor below the image's bottom edge is the robot's own zone
    max_unseen_frac: float = 0.05  # of a clearance circle's area
    robot_zone: np.ndarray = field(init=False)

    def __post_init__(self):
        self._T_cam_robot = np.linalg.inv(self.T_robot_cam)
        self.robot_zone = self._below_bottom_edge() if self.bottom_edge_free else np.zeros(self.grid.shape, bool)
        # Floor a clearance circle may cover without counting as unseen: visible floor and the
        # robot's own zone. Everything else (including beyond the grid) is unseen.
        self.unseen = ~(self.visible | self.robot_zone)
        self._frac_cache = {}

    def unseen_frac(self, clearance_m: float) -> np.ndarray:
        """Share of the area of a circle of radius ``clearance_m`` around each cell that is unseen."""
        key = round(clearance_m, 4)
        if key not in self._frac_cache:
            from scipy.signal import fftconvolve
            k = int(math.ceil(clearance_m / self.grid.res))
            yy, xx = np.mgrid[-k:k + 1, -k:k + 1]
            disc = ((yy * yy + xx * xx) * self.grid.res ** 2 <= clearance_m ** 2).astype(np.float64)
            pad = np.pad(self.unseen.astype(np.float64), k, constant_values=1.0)
            self._frac_cache[key] = np.clip(fftconvolve(pad, disc, mode="valid") / disc.sum(), 0.0, 1.0)  # FFT round-off
        return self._frac_cache[key]

    def clear(self, clearance_m: float) -> np.ndarray:
        """Free, visible cells with no obstacle within ``clearance_m`` (visibility of the circle
        not considered)."""
        return self.free & (self.clearance >= clearance_m)

    def _below_bottom_edge(self) -> np.ndarray:
        """Grid cells in front of the camera that project below the image's bottom edge, within
        its width: the floor between the robot and the nearest visible floor."""
        ctr = self.grid.centres()
        pc = G.transform(np.concatenate([ctr, np.zeros(ctr.shape[:2] + (1,))], -1), self._T_cam_robot)
        z = pc[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = self.K[0, 0] * pc[..., 0] / z + self.K[0, 2]
            v = self.K[1, 1] * pc[..., 1] / z + self.K[1, 2]
        return (z > 1e-6) & (v >= self.height - 0.5) & (u >= -0.5) & (u < self.width - 0.5)

    @classmethod
    def from_view_geometry(cls, vg: dict, **kw) -> "LabelGeometry":
        cam = vg["meta"]["camera"]
        return cls(vg["grid"], vg["free"], vg["visible"], vg["obstacle"], vg["clearance"], vg["pixels"]["classes"],
                   vg["pixels"]["points_robot"], np.asarray(cam["K"]), vg["pixels"]["T_robot_cam"], cam["width"],
                   cam["height"], **kw)

    def project(self, xy) -> tuple:
        """Robot-frame floor point -> (u, v) pixel-centre coordinates, or None if not in the image."""
        pc = G.transform(np.array([xy[0], xy[1], 0.0]), self._T_cam_robot)
        if pc[2] <= 1e-6:
            return None
        u, v = self.K[0, 0] * pc[0] / pc[2] + self.K[0, 2], self.K[1, 1] * pc[1] / pc[2] + self.K[1, 2]
        if not (-0.5 <= u < self.width - 0.5 and -0.5 <= v < self.height - 0.5):
            return None
        return float(u), float(v)

    def valid(self, clearance_m: float) -> np.ndarray:
        """Cells where a waypoint with this clearance is valid: clear of obstacles, and at most
        ``max_unseen_frac`` of its clearance circle unseen."""
        if clearance_m <= 0:
            return self.free
        return self.clear(clearance_m) & (self.unseen_frac(clearance_m) <= self.max_unseen_frac + 1e-9)

    def tolerance(self, prompt: Prompt, frac: float, min_m: float) -> float:
        return max(min_m, frac * prompt.named_distance())

    def _window(self, xy, r):
        """Cells within r of xy: (rows, cols, centres) of the bounding window and a mask."""
        g = self.grid
        R, C = g.shape
        r0 = max(0, int(math.floor((xy[0] - r) / g.res)))
        r1 = min(R, int(math.ceil((xy[0] + r) / g.res)) + 1)
        c0 = max(0, int(math.floor((g.side - xy[1] - r) / g.res)))
        c1 = min(C, int(math.ceil((g.side - xy[1] + r) / g.res)) + 1)
        rr, cc = np.mgrid[r0:r1, c0:c1]
        ctr = np.stack([(rr + 0.5) * g.res, g.side - (cc + 0.5) * g.res], -1)
        inside = np.hypot(ctr[..., 0] - xy[0], ctr[..., 1] - xy[1]) <= r
        return rr, cc, ctr, inside

    def max_clearance_near(self, xy, r) -> float | None:
        """Largest clearance from obstacles of any free, visible cell within r of xy (-1 if none;
        None if unbounded, i.e. no obstacle in the grid)."""
        rr, cc, _, inside = self._window(xy, r)
        ok = inside & self.free[rr, cc]
        if not ok.any():
            return -1.0
        m = float(self.clearance[rr, cc][ok].max())
        return m if np.isfinite(m) else None

    def _obstacle_covering_seen(self, xy, uv):
        """Whether the camera sees the obstacle standing on an occupied spot. Returns (seen,
        trace_from): ``trace_from`` is the robot-frame (x, y) of the seen surface when the second
        test below decided it, else None.

        The surface the camera sees at the spot's pixel (whatever its pixel class: the bottom
        few cm of an obstacle are classed as floor) counts as the obstacle on the spot if
        - it lies within ``covered_radius_m`` of the spot horizontally (a thin obstacle, or the
          floor at the spot, e.g. under a table), or
        - the floor from below it to the spot is occupied all the way ("same obstacle"): the
          camera sees the front of a deep obstacle (a sofa, a bed, a wall) whose footprint
          holds the spot. The first ``trace_slack_m`` next to the surface may be free (the map
          and the depth disagree by a cell or two at edges).
        Otherwise something else, with open floor between, hides the spot."""
        u, v = int(round(uv[0])), int(round(uv[1]))
        p = self.points_robot[v, u]
        if not np.isfinite(p).all():
            return False, None
        d = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
        if d <= self.covered_radius_m:
            return True, None
        n = max(2, int(math.ceil(d / (0.5 * self.grid.res))) + 1)
        t = np.linspace(0.0, 1.0, n)
        seg = p[None, :2] + (np.asarray(xy, dtype=np.float64)[None] - p[None, :2]) * t[:, None]
        seg = seg[t * d >= self.trace_slack_m]
        rc = self.grid.cell_of(seg)
        if (rc[:, 0] < 0).any() or not self.obstacle[rc[:, 0], rc[:, 1]].all():
            return False, None
        return True, [float(p[0]), float(p[1])]

    def label(self, prompt: Prompt, tol_frac: float, tol_min: float) -> dict:
        """Outcome dict: {"type": "point", "xy", "px", "moved_m"} or {"type": "refusal", "reason"};
        always with "tolerance_m" and "max_clearance_m" (near the named spot)."""
        xy = prompt.nominal_xy()
        tol = self.tolerance(prompt, tol_frac, tol_min)
        out = {"tolerance_m": round(tol, 4)}
        rc = self.grid.cell_of(xy)
        uv = self.project(xy)
        if rc[0] < 0 or uv is None:
            return dict(out, type="refusal", reason="not_visible", why="outside the image or grid", max_clearance_m=None)
        r, c = int(rc[0]), int(rc[1])
        if self.obstacle[r, c]:
            seen, trace_from = self._obstacle_covering_seen(xy, uv)
            if not seen:
                return dict(out, type="refusal", reason="not_visible", why="occupied, obstacle not in view", max_clearance_m=None)
            if trace_from is not None:  # seen as the front of a deep obstacle; checked against walls later
                out["trace_from"] = trace_from
        elif not self.visible[r, c]:
            return dict(out, type="refusal", reason="not_visible", why="free floor hidden", max_clearance_m=None)
        m = self.max_clearance_near(xy, tol)
        out["max_clearance_m"] = None if m is None else round(m, 4)
        need = prompt.clearance_m()
        valid = self.valid(need)
        if valid[r, c]:
            return dict(out, type="point", xy=[float(xy[0]), float(xy[1])], px=list(uv), moved_m=0.0)
        rr, cc, ctr, inside = self._window(xy, tol)
        ok = inside & valid[rr, cc]
        if not ok.any():
            if (inside & self.clear(need)[rr, cc]).any():
                return dict(out, type="refusal", reason="not_visible",
                            why=f"clearance circle more than {100 * self.max_unseen_frac:.0f}% unseen")
            return dict(out, type="refusal", reason="no_valid_waypoint", why="no valid point within the tolerance")
        d = np.where(ok, np.hypot(ctr[..., 0] - xy[0], ctr[..., 1] - xy[1]), np.inf)
        k = np.unravel_index(int(np.argmin(d)), d.shape)
        q = ctr[k]
        uv_q = self.project(q)
        if uv_q is None:  # a valid cell is visible, so this should not happen
            return dict(out, type="refusal", reason="no_valid_waypoint", why="nearest valid point projects outside")
        return dict(out, type="point", xy=[float(q[0]), float(q[1])], px=list(uv_q), moved_m=round(float(d[k]), 4))


# ------------------------------------------------------------------------------- sampling


def _steps(lo, hi, step):
    n = int(round((hi - lo) / step))
    return [lo + i * step for i in range(n + 1)]


def sample_kind(cfg, rng: np.random.Generator) -> str:
    w = np.asarray(cfg.type_mix, dtype=float)
    return ["A1", "A2", "A3"][int(rng.choice(3, p=w / w.sum()))]


def sample_prompt(cfg, rng: np.random.Generator, with_clearance: bool | None = None, kind: str | None = None) -> Prompt:
    """A random A1/A2/A3 prompt (``cfg`` is ``data_config.LabelCfg``), named distance in range."""
    lo, hi = cfg.distance_m
    kind = kind or sample_kind(cfg, rng)
    if with_clearance is None:
        with_clearance = bool(rng.random() < cfg.clearance_share)
    clearance = int(rng.choice(_steps(cfg.clearance_cm[0], cfg.clearance_cm[1], cfg.clearance_step_cm))) if with_clearance else None
    dists = [round(x, 1) for x in _steps(lo, hi, cfg.ahead_step_m)]
    sign = 1 if rng.random() < 0.5 else -1
    for _ in range(100):
        d = float(rng.choice(dists))
        p = Prompt(kind, d, clearance_cm=clearance, phrasing=int(rng.integers(len(TEMPLATES[kind]))),
                   clearance_phrasing=int(rng.integers(len(CLEARANCE_TEMPLATES))))
        if kind == "A2":
            p.side_cm = sign * int(rng.choice(_steps(cfg.side_cm[0], cfg.side_cm[1], cfg.side_step_cm)))
        elif kind == "A3":
            p.angle_deg = sign * int(rng.choice(_steps(cfg.angle_deg[0], cfg.angle_deg[1], cfg.angle_step_deg)))
        if lo - 1e-9 <= p.named_distance() <= hi + 1e-9:
            return p
    raise RuntimeError("could not sample a prompt within the distance range")


def _find(geo, cfg, rng, want: str, with_clearance=None, kind=None):
    """A prompt of the given kind and clearance flag whose outcome is ``want``. The kind and flag
    are fixed per slot so the configured mix holds (some kinds fail more often than others)."""
    for _ in range(cfg.max_tries):
        p = sample_prompt(cfg, rng, with_clearance, kind)
        o = geo.label(p, cfg.tolerance_frac, cfg.tolerance_min_m)
        got = o["type"] if o["type"] == "point" else o["reason"]
        if got == want:
            return p, o
    return None


def _near_miss_pair(geo, cfg, rng, kind=None):
    """(negative, positive): the same spot, asked a clearance one step above what is available
    near it (no valid waypoint) and one at or below it (a valid waypoint exists)."""
    step = cfg.clearance_step_cm / 100.0
    for _ in range(cfg.max_tries):
        p = sample_prompt(cfg, rng, with_clearance=True, kind=kind)
        o = geo.label(p, cfg.tolerance_frac, cfg.tolerance_min_m)
        m = o.get("max_clearance_m")
        if m is None or m < cfg.clearance_cm[0] / 100.0:
            continue
        neg_c = int(round((math.floor(m / step + 1e-9) + 1) * step * 100))
        pos_c = neg_c - cfg.clearance_step_cm
        if neg_c > cfg.clearance_cm[1] or pos_c < cfg.clearance_cm[0]:
            continue
        neg = Prompt(p.type, p.distance_m, p.side_cm, p.angle_deg, neg_c, p.phrasing, p.clearance_phrasing)
        pos = Prompt(p.type, p.distance_m, p.side_cm, p.angle_deg, pos_c, p.phrasing, p.clearance_phrasing)
        on = geo.label(neg, cfg.tolerance_frac, cfg.tolerance_min_m)
        op = geo.label(pos, cfg.tolerance_frac, cfg.tolerance_min_m)
        if on["type"] == "refusal" and on["reason"] == "no_valid_waypoint" and op["type"] == "point":
            return (neg, on), (pos, op)
    return None


def make_view_prompts(geo: LabelGeometry, cfg, rng: np.random.Generator) -> list:
    """``cfg.prompts_per_view`` (prompt, outcome, tags) for one view, following the mix."""
    out, seen = [], set()

    def add(p, o, **tags):
        if p.text() in seen:
            return False
        seen.add(p.text())
        out.append((p, o, tags))
        return True

    n = cfg.prompts_per_view
    for _ in range(20 * n):  # duplicates are skipped; bounded
        if len(out) >= n:
            break
        r = rng.random()
        kind = sample_kind(cfg, rng)
        with_c = bool(rng.random() < cfg.clearance_share)
        if r < cfg.no_valid_share:
            if n - len(out) >= 2 and rng.random() < cfg.near_miss_share:
                pair = _near_miss_pair(geo, cfg, rng, kind)
                if pair:
                    pid = f"nm{len(out)}"
                    if add(*pair[0], near_miss=pid, role="negative"):
                        add(*pair[1], near_miss=pid, role="positive")
                    continue
            got = _find(geo, cfg, rng, "no_valid_waypoint", with_c, kind)
        elif r < cfg.no_valid_share + cfg.not_visible_share:
            got = _find(geo, cfg, rng, "not_visible", with_c, kind)
        else:
            got = None
        if got is None:
            got = _find(geo, cfg, rng, "point", with_c, kind)
        if got is None:
            break  # this view cannot serve more prompts
        add(*got)
    return out

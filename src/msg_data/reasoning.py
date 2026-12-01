"""Phase 4 reasoning traces for waypoint instructions, written from the view's geometry with fixed
sentence patterns (user decisions, 2026-11-30): state the target, name the obstacles that matter
(marked with a point on the image), measure, then answer.

A trace is stored without names and pixel syntax: ``text`` holds placeholders ``<ref0>``,
``<ref1>`` ... for the obstacles, and ``refs`` holds each obstacle's robot-frame floor point
(``xy``), the pixel where the camera sees it (``px``, or None) and later its ``name``
(SAM 3, ``scripts/name_obstacles.py``; None = unnamed). ``render_trace`` turns that into the
training text: "the sofa <points ...>sofa</points>" or "an obstacle <points ...>obstacle</points>".
The answer follows "Answer:" (``msg_model.formatting.parse_answer`` reads after the last one).

Cases (from the label): ``point`` (the target itself is valid), ``moved`` (a nearby valid spot
within the tolerance), ``no_valid``, and the four "not visible" reasons: ``outside``,
``hidden_floor``, ``hidden_obstacle`` (both: something in front hides the target),
``unseen_circle`` (too much of the clearance circle hidden).
"""

from __future__ import annotations

import math

import numpy as np

from . import geometry as G
from .labels import LabelGeometry, Prompt

SEEN_RADIUS_M = 0.15  # the surface seen at an obstacle pixel must lie this close to the obstacle (horizontally)
LOOK_HEIGHTS_M = (0.1, 0.2, 0.35, 0.5, 0.8)  # heights tried, lowest first, to find where the camera sees an obstacle
NEAR_FREE_M = 0.5  # without a clearance request, the nearest obstacle is mentioned only within this distance


# ------------------------------------------------------------------------------ geometry


def _project3(geo: LabelGeometry, p) -> tuple | None:
    pc = geo._T_cam_robot[:3, :3] @ np.asarray(p, dtype=np.float64) + geo._T_cam_robot[:3, 3]
    if pc[2] <= 1e-6:
        return None
    u, v = geo.K[0, 0] * pc[0] / pc[2] + geo.K[0, 2], geo.K[1, 1] * pc[1] / pc[2] + geo.K[1, 2]
    if not (-0.5 <= u < geo.width - 0.5 and -0.5 <= v < geo.height - 0.5):
        return None
    return float(u), float(v)


def seen_pixel(geo: LabelGeometry, xy) -> tuple | None:
    """A pixel where the camera sees the obstacle standing at floor point ``xy``: the point above
    ``xy`` at the lowest of ``LOOK_HEIGHTS_M`` whose seen surface lies within ``SEEN_RADIUS_M`` of
    ``xy`` on a pixel classed obstacle. None if the obstacle there is hidden at every height."""
    for h in LOOK_HEIGHTS_M:
        uv = _project3(geo, [xy[0], xy[1], h])
        if uv is None:
            continue
        r, c = int(round(uv[1])), int(round(uv[0]))
        p = geo.points_robot[r, c]
        # The surface seen there must be the obstacle: a pixel classed obstacle (at least 5 cm
        # above the floor; the floor's depth noise of a few cm made a plain height test pass on
        # floor just in front of obstacles), and near the obstacle cell.
        if geo.classes[r, c] == G.OBSTACLE and np.isfinite(p).all() and math.hypot(p[0] - xy[0], p[1] - xy[1]) <= SEEN_RADIUS_M:
            return uv
    return None


def obstacle_refs(geo: LabelGeometry, xy, radius: float, n_try: int = 40) -> list:
    """Up to two obstacles near floor point ``xy`` (robot frame), as dicts ``{"xy", "px",
    "dist_m"}``: the nearest obstacle cell the camera sees (``dist_m`` from ``xy``), then the
    nearest seen one on the other side (direction from ``xy`` at least 90 degrees away). Among the
    ``n_try`` nearest obstacle cells within ``radius``; if none of them is seen, the nearest cell
    with ``px`` None."""
    rr, cc, ctr, inside = geo._window(np.asarray(xy, dtype=np.float64), radius)
    occ = inside & geo.obstacle[rr, cc]
    if not occ.any():
        return []
    pts = ctr[occ]
    d = np.hypot(pts[:, 0] - xy[0], pts[:, 1] - xy[1])
    order = np.argsort(d)[:n_try]
    seen = [(pts[i], float(d[i]), seen_pixel(geo, pts[i])) for i in order]
    seen_ok = [s for s in seen if s[2] is not None]
    if not seen_ok:
        p, dist, _ = seen[0]
        return [{"xy": [float(p[0]), float(p[1])], "px": None, "dist_m": round(dist, 4)}]
    first = seen_ok[0]
    out = [first]
    a = first[0] - np.asarray(xy)
    for p, dist, px in seen_ok[1:]:
        b = p - np.asarray(xy)
        if np.dot(a, b) <= 0:  # 90 degrees or more apart
            out.append((p, dist, px))
            break
    return [{"xy": [float(p[0]), float(p[1])], "px": [px[0], px[1]], "dist_m": round(dist, 4)} for p, dist, px in out]


def occluder_ref(geo: LabelGeometry, xy) -> dict | None:
    """What hides floor point ``xy``: the surface seen at its pixel (``px`` = that pixel; ``xy`` =
    the surface's floor position)."""
    uv = geo.project(xy)
    if uv is None:
        return None
    p = geo.points_robot[int(round(uv[1])), int(round(uv[0]))]
    if not np.isfinite(p).all():
        return None
    return {"xy": [float(p[0]), float(p[1])], "px": [uv[0], uv[1]], "dist_m": round(float(math.hypot(p[0] - xy[0], p[1] - xy[1])), 4)}


# ------------------------------------------------------------------------------- text


def _m(x: float) -> str:
    return f"{x:.2f} m"


def _cm(x: float) -> str:
    return f"{int(round(100 * x))} cm"


def where(xy) -> str:
    """'1.80 m ahead, 0.30 m to the right' (robot frame; y > 0 is left)."""
    x, y = float(xy[0]), float(xy[1])
    if abs(y) < 0.005:
        return f"{_m(x)} ahead"
    return f"{_m(x)} ahead, {_m(abs(y))} to the {'left' if y > 0 else 'right'}"


def target_sentence(p: Prompt) -> str:
    if p.type == "A1":
        s = f"Target: {_m(p.distance_m)} ahead"
    elif p.type == "A2":
        side = f", {abs(p.side_cm)} cm to the {'left' if p.side_cm > 0 else 'right'}" if p.side_cm else ""
        s = f"Target: {_m(p.distance_m)} ahead{side}"
    else:
        ang = f", {abs(p.angle_deg)}° to the {'left' if p.angle_deg > 0 else 'right'}" if p.angle_deg else " ahead"
        s = f"Target: {_m(p.distance_m)} away{ang}"
    if p.clearance_cm:
        s += f", at least {p.clearance_cm} cm from obstacles"
    return s + "."


def _ref_phrase(k: int, ref: dict, with_where: bool = True) -> str:
    """'<ref0>, 1.80 m ahead, 0.30 m to the right' (the placeholder becomes 'the sofa <point>')."""
    tag = f"<ref{k}>" if ref.get("px") is not None else f"<ref{k}:nopx>"
    return f"{tag}, {where(ref['xy'])}" if with_where else tag


def build_trace(rec: dict, geo: LabelGeometry, cfg_labels) -> dict | None:
    """The reasoning for one waypoint instruction record (``instructions.jsonl``), or None for
    records it cannot explain. Returns ``{"id", "case", "text", "refs", "answer"}``."""
    p = Prompt(**{k: v for k, v in rec["prompt"].items() if k in ("type", "distance_m", "side_cm", "angle_deg", "clearance_cm")})
    lab, ans = rec["label"], rec["answer"]
    xy = np.asarray(p.nominal_xy(), dtype=np.float64)
    need = p.clearance_m()
    tol = float(lab["tolerance_m"])
    lines = [target_sentence(p)]
    refs: list = []

    def add_refs(rs, lead: str):
        for r in rs:
            k = len(refs)
            refs.append(r)
            lines.append(f"{lead if k == 0 else 'Also'}: {_ref_phrase(k, r)}, {_cm(r['dist_m'])} from the target.")

    if ans["type"] == "refusal" and ans["reason"] == "not_visible":
        why = lab.get("why", "")
        if why.startswith("outside"):
            case = "outside"
            lines.append("The target is outside the image.")
        elif why.startswith("clearance circle"):
            case = "unseen_circle"
            lines.append(f"Too much of the floor within {p.clearance_cm} cm of the target is hidden to check the clearance.")
        else:
            case = "hidden_floor" if why.startswith("free floor") else "hidden_obstacle"
            occ = occluder_ref(geo, xy)
            if occ is None:
                lines.append("The floor at the target is hidden.")
            else:
                refs.append(occ)
                lines.append(f"The target is hidden behind <ref0>, {where(occ['xy'])}.")
        return {"id": rec["id"], "case": case, "text": "\n".join(lines), "refs": refs, "answer": ans}

    r, c = (int(v) for v in geo.grid.cell_of(xy))
    on_obstacle = bool(geo.obstacle[r, c])
    radius = (max(need, 0.0) + tol + 0.3) if need > 0 else NEAR_FREE_M
    near = obstacle_refs(geo, xy, radius)
    if on_obstacle:
        # The label already checked that the surface seen at the target's pixel is the obstacle
        # on the target (within reach, or the front of a deep obstacle), so mark that pixel.
        on = occluder_ref(geo, xy)
        if on is not None:
            refs.append(dict(on, dist_m=0.0))
            lines.append("The target is on <ref0>.")
        else:
            lines.append("The target is on an obstacle.")
        near = []  # the obstacle on the target is the one that matters
    if need > 0:
        if near:
            add_refs(near, "Nearest obstacle")
        have = 0.0 if on_obstacle else float(geo.clearance[r, c])
        hidden_part = False
        if not on_obstacle:
            enough = have >= need - 1e-9
            hidden_part = enough and geo.unseen_frac(need)[r, c] > geo.max_unseen_frac + 1e-9
            if not enough:
                verdict = f"less than {p.clearance_cm} cm"
            elif hidden_part:
                verdict = f"but too much of the floor within {p.clearance_cm} cm of it is hidden to check"
            else:
                verdict = "enough"
            lines.append(f"Clearance at the target: {_cm(min(have, 9.99))}, {verdict}.")
    elif near and not on_obstacle:
        add_refs(near[:1], "Nearest obstacle")

    if ans["type"] == "point":
        moved = float(lab.get("moved_m") or 0.0)
        if moved > 0:
            case = "moved"
            what = (f"with {p.clearance_cm} cm clearance" + (", all in view" if hidden_part else "")) if need > 0 else "of open floor"
            lines.append(f"Nearest spot {what}: {where(lab['xy'])}, {_cm(moved)} from the target, "
                         f"within the {_cm(tol)} tolerance.")
        else:
            case = "point"
            if need <= 0:
                lines.append("The target is open floor.")
        return {"id": rec["id"], "case": case, "text": "\n".join(lines), "refs": refs, "answer": ans}

    # no valid waypoint
    m = lab.get("max_clearance_m")
    if need > 0 and m is not None and m >= 0:
        lines.append(f"Most clearance within {_cm(tol)} of the target: {_cm(m)}, less than {p.clearance_cm} cm.")
    else:
        lines.append(f"No open floor within {_cm(tol)} of the target.")
    return {"id": rec["id"], "case": "no_valid", "text": "\n".join(lines), "refs": refs, "answer": ans}


def render_trace(trace: dict, point_string) -> str:
    """Trace text with obstacles filled in. ``point_string(px, label)`` -> pixel syntax (from
    ``msg_model.formatting``). Named obstacles: "the sofa <points ...>sofa</points>"; unnamed:
    "an obstacle <points ...>obstacle</points>"; without a pixel, no point."""
    text = trace["text"]
    for k, ref in enumerate(trace["refs"]):
        name = ref.get("name")
        noun = f"the {name}" if name else "an obstacle"
        if f"<ref{k}:nopx>" in text:
            text = text.replace(f"<ref{k}:nopx>", noun)
        else:
            text = text.replace(f"<ref{k}>", f"{noun} {point_string(ref['px'], name or 'obstacle')}")
    return text

"""Waypoint evaluation (design Section 7): judge each prediction against the label geometry,
then summarise.

The labels are the ground truth. A predicted pixel is judged where its camera ray meets the
floor (robot frame), with the same visible-floor, obstacle and clearance maps the labels were
made from (``LabelGeometry``). A pixel on top of a sofa therefore lands inside the sofa's
footprint and fails.

Per instruction (``judge``):

- gold answer: "point", "no_valid_waypoint" or "not_visible"; predicted answer: the same three,
  or "unparsed" (no point and no exact refusal sentence; also a bare distance).
- outcome (the design's four, plus unparsed):

  | gold \\ predicted | point                          | refusal (either reason) | unparsed |
  |------------------|--------------------------------|-------------------------|----------|
  | point (feasible) | correct_point / wrong_point    | false_refusal           | unparsed |
  | refusal          | false_acceptance (unsafe)      | correct_refusal         | unparsed |

  correct_point uses the training tolerance; ``success`` also holds the result at 5/10/20 cm
  and 5/10/20% of the named distance. A point succeeds at tolerance T if its floor cell is valid
  for the asked clearance (free, visible, clearance, at most 5% of the clearance circle unseen;
  ``LabelGeometry.valid``) and it is within T of the named spot. Clearance is never relaxed.
- for predicted points: ``dist_region_m`` (main distance error: to the nearest valid cell
  centre within the training tolerance of the named spot; 0 if the point succeeds; None if
  there is no valid region), ``dist_named_m`` (to the named spot), ``clearance_shortfall_m``
  (asked clearance minus the clearance at the point, 0 if enough; prompts with a clearance
  only), ``cell`` (where the point landed: free / obstacle / hidden / outside_grid /
  above_horizon).

An unparsed output counts as a failure for feasible cases and as "not refused" for refusal
recall, but not as a false acceptance (it points nowhere).
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import numpy as np

from . import geometry as G
from .labels import LabelGeometry, Prompt

TOLERANCES = {"5cm": ("abs", 0.05), "10cm": ("abs", 0.10), "20cm": ("abs", 0.20),
              "5%": ("frac", 0.05), "10%": ("frac", 0.10), "20%": ("frac", 0.20)}
TRAIN_TOL = "train"  # max(tolerance_min_m, tolerance_frac * named distance), as in the labels
REFUSAL_REASONS = ("no_valid_waypoint", "not_visible")


def answer_class(answer: dict) -> str:
    if answer.get("type") == "point":
        return "point"
    if answer.get("type") == "refusal" and answer.get("reason") in REFUSAL_REASONS:
        return answer["reason"]
    return "unparsed"


def prompt_of(rec: dict) -> Prompt:
    p = rec["prompt"]
    return Prompt(p["type"], p["distance_m"], p["side_cm"], p["angle_deg"], p["clearance_cm"])


def floor_point(geo: LabelGeometry, px) -> np.ndarray | None:
    """Robot-frame (x, y) where the camera ray through pixel (u, v) meets the floor, or None if
    the ray does not go down."""
    ray = np.linalg.inv(geo.K) @ np.array([float(px[0]), float(px[1]), 1.0])
    o, d = geo.T_robot_cam[:3, 3], geo.T_robot_cam[:3, :3] @ ray
    if d[2] >= -1e-9:
        return None
    # Rounded to 1 micrometre: named spots are multiples of 10 cm, so they lie exactly on cell
    # corners, and float error from the round trip pixel -> floor would pick a neighbouring cell.
    return np.round((o + d * (-o[2] / d[2]))[:2], 6)


def tolerance_m(name: str, named_distance: float, tol_frac: float, tol_min: float) -> float:
    if name == TRAIN_TOL:
        return max(tol_min, tol_frac * named_distance)
    kind, v = TOLERANCES[name]
    return v if kind == "abs" else v * named_distance


def judge_point(geo: LabelGeometry, prompt: Prompt, px, tol_frac: float, tol_min: float) -> dict:
    """Success at every tolerance and the miss measures for one predicted pixel."""
    names = list(TOLERANCES) + [TRAIN_TOL]
    nominal, named = prompt.nominal_xy(), prompt.named_distance()
    need = prompt.clearance_m()
    out = {"success": {n: False for n in names}, "dist_region_m": None, "dist_named_m": None,
           "clearance_shortfall_m": None, "cell": None}
    q = floor_point(geo, px)
    if q is None:
        out["cell"] = "above_horizon"
        return out
    d_named = float(np.hypot(*(q - nominal)))
    out["dist_named_m"] = round(d_named, 4)  # rounded for the record only; compared unrounded below
    valid = geo.valid(need)
    rc = geo.grid.cell_of(q)
    inside = rc[0] >= 0
    if not inside:
        out["cell"] = "outside_grid"
    else:
        r, c = int(rc[0]), int(rc[1])
        out["cell"] = "obstacle" if geo.obstacle[r, c] else ("free" if geo.visible[r, c] else "hidden")
        if need > 0:
            have = 0.0 if geo.obstacle[r, c] else float(geo.clearance[r, c])
            out["clearance_shortfall_m"] = round(max(0.0, need - have), 4)
        for n in names:
            out["success"][n] = bool(valid[r, c]) and d_named <= tolerance_m(n, named, tol_frac, tol_min) + 1e-9
    tol = tolerance_m(TRAIN_TOL, named, tol_frac, tol_min)
    rr, cc, ctr, win = geo._window(nominal, tol)
    ok = win & valid[rr, cc]
    if out["success"][TRAIN_TOL]:
        out["dist_region_m"] = 0.0
    elif ok.any():
        out["dist_region_m"] = round(float(np.min(np.hypot(ctr[ok][:, 0] - q[0], ctr[ok][:, 1] - q[1]))), 4)
    return out


def judge(rec: dict, pred: dict, geo: LabelGeometry, tol_frac: float, tol_min: float) -> dict:
    """One instruction record + its parsed prediction -> a judged row."""
    gold, got = answer_class(rec["answer"]), answer_class(pred)
    prompt = prompt_of(rec)
    row = {"id": rec["id"], "split": rec.get("split"), "gold": gold, "pred": got, "type": prompt.type,
           "named_distance_m": round(prompt.named_distance(), 4), "clearance_cm": prompt.clearance_cm,
           "role": rec.get("role"), "wall_flag": rec.get("wall_flag"),
           "max_clearance_m": rec["label"].get("max_clearance_m")}
    if got == "point":
        row.update(judge_point(geo, prompt, pred["px"], tol_frac, tol_min))
    if got == "unparsed":
        row["outcome"] = "unparsed"
    elif gold == "point":
        row["outcome"] = ("correct_point" if row["success"][TRAIN_TOL] else "wrong_point") if got == "point" else "false_refusal"
    else:
        row["outcome"] = "false_acceptance" if got == "point" else "correct_refusal"
    return row


# ------------------------------------------------------------------------------ summary


def _rate(num: int, den: int):
    return None if den == 0 else round(num / den, 4)


def _stats(values: list) -> dict:
    v = np.array([x for x in values if x is not None], dtype=np.float64)
    if len(v) == 0:
        return {"n": 0}
    return {"n": int(len(v)), "median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
            "p90": round(float(np.percentile(v, 90)), 4)}


def summarise(rows: list) -> dict:
    """Headline numbers (design Section 7) and breakdowns from judged rows."""
    n = len(rows)
    feas = [r for r in rows if r["gold"] == "point"]
    infeas = [r for r in rows if r["gold"] != "point"]
    pointed = [r for r in feas if r["pred"] == "point"]
    refused = [r for r in rows if r["pred"] in REFUSAL_REASONS]
    names = list(TOLERANCES) + [TRAIN_TOL]
    s = {"n": n, "n_feasible": len(feas), "n_infeasible": len(infeas),
         "parse_rate": _rate(sum(r["pred"] != "unparsed" for r in rows), n),
         "outcomes": dict(Counter(r["outcome"] for r in rows))}
    s["pointing_all_feasible"] = {t: _rate(sum(r["success"][t] for r in pointed), len(feas)) for t in names}
    s["pointing_when_pointed"] = {t: _rate(sum(r["success"][t] for r in pointed), len(pointed)) for t in names}
    s["refusal_precision"] = _rate(sum(r["gold"] != "point" for r in refused), len(refused))
    s["refusal_recall"] = _rate(sum(r["pred"] in REFUSAL_REASONS for r in infeas), len(infeas))
    s["false_acceptance_rate"] = _rate(sum(r["pred"] == "point" for r in infeas), len(infeas))
    s["false_refusal_rate"] = _rate(sum(r["pred"] in REFUSAL_REASONS for r in feas), len(feas))
    for reason in REFUSAL_REASONS:
        tp = sum(r["pred"] == reason and r["gold"] == reason for r in rows)
        s[f"{reason}_precision"] = _rate(tp, sum(r["pred"] == reason for r in rows))
        s[f"{reason}_recall"] = _rate(tp, sum(r["gold"] == reason for r in rows))
    classes = ["point", *REFUSAL_REASONS]
    s["confusion"] = {g: {p: sum(r["gold"] == g and r["pred"] == p for r in rows) for p in classes + ["unparsed"]} for g in classes}
    missed = [r for r in pointed if not r["success"][TRAIN_TOL]]
    s["miss_dist_region_m"] = _stats([r["dist_region_m"] for r in missed])
    s["miss_dist_named_m"] = _stats([r["dist_named_m"] for r in missed])
    s["miss_clearance_shortfall_m"] = _stats([r["clearance_shortfall_m"] for r in missed if r["clearance_cm"]])
    s["miss_cell"] = dict(Counter(r["cell"] for r in missed))
    s["breakdown"] = breakdowns(rows)
    return s


def _gap_bin(r: dict) -> str | None:
    """For "no valid waypoint" cases with a clearance: how far the best clearance near the spot
    falls short of the asked one."""
    if r["gold"] != "no_valid_waypoint" or not r["clearance_cm"] or r["max_clearance_m"] is None:
        return None
    gap = r["clearance_cm"] / 100.0 - max(r["max_clearance_m"], 0.0)
    for hi, name in ((0.05, "gap <= 5 cm"), (0.10, "gap 5-10 cm"), (0.20, "gap 10-20 cm")):
        if gap <= hi + 1e-9:
            return name
    return "gap > 20 cm"


def breakdowns(rows: list) -> dict:
    """Training-tolerance success on feasible cases and refusal recall, per group."""
    groups = defaultdict(list)
    for r in rows:
        d = r["named_distance_m"]
        groups[f"type {r['type']}"].append(r)
        groups[f"distance {int(math.floor(min(d, 3.999)))}-{int(math.floor(min(d, 3.999))) + 1} m"].append(r)
        groups["with clearance" if r["clearance_cm"] else "no clearance"].append(r)
        if r["role"] == "negative":
            groups["near-miss negative"].append(r)
        if r["wall_flag"]:
            groups["wall-flagged"].append(r)
        g = _gap_bin(r)
        if g:
            groups[g].append(r)
    out = {}
    for k in sorted(groups):
        rs = groups[k]
        feas = [r for r in rs if r["gold"] == "point"]
        inf = [r for r in rs if r["gold"] != "point"]
        out[k] = {"n": len(rs),
                  "pointing_all_feasible": _rate(sum(r["pred"] == "point" and r["success"][TRAIN_TOL] for r in feas), len(feas)),
                  "refusal_recall": _rate(sum(r["pred"] in REFUSAL_REASONS for r in inf), len(inf))}
    return out


# ------------------------------------------------------------------------------ running


def judge_records(recs: list, preds: dict, run_dir, data_cfg) -> list:
    """Judge waypoint instruction records (sorted so a view's records are together) against
    predictions ``{instruction_id: pred}``, loading each view's geometry once (from the
    ``<run>/cache/geometry`` overrule cache and the scene occupancy cache)."""
    from pathlib import Path

    from .interiorgs.view_geometry import scene_occupancy, view_geometry
    run_dir = Path(run_dir)
    lc = data_cfg.labels
    out, occ, geo_cache = [], {}, {}
    for rec in sorted(recs, key=lambda r: r["id"]):
        sid = rec["view"].split("/")[1].rsplit("_v", 1)[0]
        if sid not in occ:
            occ.clear()
            occ[sid] = scene_occupancy(sid, data_cfg)
        if rec["view"] not in geo_cache:
            geo_cache.clear()
            vg = view_geometry(run_dir / rec["view"], data_cfg, occ[sid], cache_dir=run_dir / "cache" / "geometry")
            geo_cache[rec["view"]] = LabelGeometry.from_view_geometry(vg, max_unseen_frac=lc.max_unseen_frac,
                                                                    bottom_edge_free=lc.bottom_edge_free)
        out.append(judge(rec, preds.get(rec["id"], {"type": "unparsed"}), geo_cache[rec["view"]], lc.tolerance_frac,
                         lc.tolerance_min_m))
    return out


def overall_correct(rows: list) -> float | None:
    """Share of instructions answered correctly: the right point (training tolerance) or a
    refusal where one is due. The checkpoint-selection score."""
    return _rate(sum(r["outcome"] in ("correct_point", "correct_refusal") for r in rows), len(rows))

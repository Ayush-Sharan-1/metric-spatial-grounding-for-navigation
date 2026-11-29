"""The evaluator (``msg_data.evaluate``) on the analytic scene of test_geometry (floor + one box)."""

import numpy as np
import pytest

from msg_data.evaluate import TRAIN_TOL, floor_point, judge, summarise
from msg_data.labels import Prompt
from test_geometry import view  # noqa: F401  (fixture)
from test_labels import geo  # noqa: F401  (fixture)


def record(geo, p: Prompt, i=0):  # noqa: F811
    o = geo.label(p, 0.1, 0.1)
    ans = {"type": "point", "px": o["px"]} if o["type"] == "point" else {"type": "refusal", "reason": o["reason"]}
    return {"id": f"x_p{i}", "split": "val", "answer": ans, "prompt": p.to_dict(),
            "label": {k: o[k] for k in ("xy", "tolerance_m", "max_clearance_m") if k in o}}


def test_floor_point_round_trip(geo):  # noqa: F811
    xy = np.array([1.7, -0.3])
    assert floor_point(geo, geo.project(xy)) == pytest.approx(xy, abs=1e-6)
    assert floor_point(geo, (160.0, 0.0)) is None or floor_point(geo, (160.0, 0.0))[0] > 5  # top row: far or above the horizon


def test_labels_score_perfectly(geo):  # noqa: F811
    rows = []
    for i, p in enumerate([Prompt("A1", 1.5), Prompt("A2", 2.0, side_cm=40, clearance_cm=20), Prompt("A1", 2.6),
                           Prompt("A1", 3.3), Prompt("A3", 2.2, angle_deg=-10, clearance_cm=30)]):
        rec = record(geo, p, i)
        rows.append(judge(rec, rec["answer"], geo, 0.1, 0.1))
    s = summarise(rows)
    assert s["outcomes"].get("wrong_point", 0) == 0 and s["outcomes"].get("false_acceptance", 0) == 0
    assert s["pointing_all_feasible"][TRAIN_TOL] == 1.0
    assert s["refusal_recall"] in (None, 1.0) and s["refusal_precision"] in (None, 1.0)


def test_point_outcomes(geo):  # noqa: F811
    rec = record(geo, Prompt("A1", 1.5))
    assert rec["answer"]["type"] == "point"
    # A point on the box: wrong, landed on an obstacle, distance to the valid region > 0.
    on_box = {"type": "point", "px": list(geo.project(np.array([2.7, 0.0])))}
    r = judge(rec, on_box, geo, 0.1, 0.1)
    assert r["outcome"] == "wrong_point" and r["cell"] == "obstacle" and r["dist_region_m"] > 0.9
    assert r["dist_named_m"] == pytest.approx(1.2, abs=0.01)
    # 12 cm off the named spot on free floor: inside the training tolerance (15 cm at 1.5 m) and
    # at 20 cm, outside 10 cm.
    near = {"type": "point", "px": list(geo.project(np.array([1.62, 0.0])))}
    r = judge(rec, near, geo, 0.1, 0.1)
    assert r["outcome"] == "correct_point" and r["success"]["20cm"] and not r["success"]["10cm"]
    assert judge(rec, {"type": "refusal", "reason": "not_visible"}, geo, 0.1, 0.1)["outcome"] == "false_refusal"
    assert judge(rec, {"type": "unparsed"}, geo, 0.1, 0.1)["outcome"] == "unparsed"


def test_refusal_outcomes_and_summary(geo):  # noqa: F811
    rec = record(geo, Prompt("A1", 2.7, clearance_cm=30))  # on the box; no 30 cm clearance within 27 cm
    assert rec["answer"] == {"type": "refusal", "reason": "no_valid_waypoint"}
    pt = {"type": "point", "px": list(geo.project(np.array([2.7, 0.0])))}
    rows = [judge(rec, pt, geo, 0.1, 0.1),
            judge(rec, {"type": "refusal", "reason": "no_valid_waypoint"}, geo, 0.1, 0.1),
            judge(rec, {"type": "refusal", "reason": "not_visible"}, geo, 0.1, 0.1),
            judge(rec, {"type": "unparsed"}, geo, 0.1, 0.1)]
    assert [r["outcome"] for r in rows] == ["false_acceptance", "correct_refusal", "correct_refusal", "unparsed"]
    s = summarise(rows)
    assert s["refusal_recall"] == 0.5 and s["refusal_precision"] == 1.0 and s["false_acceptance_rate"] == 0.25
    assert s["no_valid_waypoint_recall"] == 0.25 and s["not_visible_precision"] == 0.0
    assert s["confusion"]["no_valid_waypoint"] == {"point": 1, "no_valid_waypoint": 1, "not_visible": 1, "unparsed": 1}

"""Phase 4 reasoning traces (``msg_data.reasoning``) on the analytic scene of test_geometry (floor
+ one box at x 2.5-3.0, y -0.3-0.4, 60 cm tall), and their training text / parsing."""

import numpy as np
import pytest

from msg_data.labels import Prompt
from msg_data.reasoning import build_trace, obstacle_refs, render_trace
from msg_model.formatting import answer_string, parse_answer, point_string
from test_geometry import view  # noqa: F401  (fixture)
from test_labels import geo  # noqa: F401  (fixture)


def record(geo, p: Prompt, rid="v_p0"):  # noqa: F811
    o = geo.label(p, 0.1, 0.1)
    if o["type"] == "point":
        ans = {"type": "point", "px": o["px"]}
        lab = {k: o[k] for k in ("xy", "moved_m", "tolerance_m", "max_clearance_m")}
    else:
        ans = {"type": "refusal", "reason": o["reason"]}
        lab = {"tolerance_m": o["tolerance_m"], "max_clearance_m": o.get("max_clearance_m"), "why": o["why"]}
    return {"id": rid, "view": "views/v", "prompt": p.to_dict(), "answer": ans, "label": lab}


def text_of(trace, names=None):
    t = dict(trace, refs=[dict(r, name=n) for r, n in zip(trace["refs"], names or [None] * len(trace["refs"]))])
    return render_trace(t, lambda px, label: point_string(px, 640, 480, label))


def test_obstacle_refs_find_the_box(geo):  # noqa: F811
    refs = obstacle_refs(geo, np.array([2.3, 0.0]), 0.6)
    assert len(refs) == 1 and refs[0]["dist_m"] == pytest.approx(0.2, abs=0.03)
    assert refs[0]["px"] is not None and 2.5 <= refs[0]["xy"][0] <= 2.56  # its front face, which the camera sees


def test_trace_cases(geo):  # noqa: F811
    # Free target with clearance: the box is the nearest obstacle; enough clearance.
    t = build_trace(record(geo, Prompt("A1", 2.2, clearance_cm=20)), geo, None)
    assert t["case"] == "point" and len(t["refs"]) == 1
    s = text_of(t, ["box"])
    assert s.startswith("Target: 2.20 m ahead, at least 20 cm from obstacles.")
    assert "Nearest obstacle: the box <points" in s and "Clearance at the target: 30 cm, enough." in s
    # Clearance moves the point (2.4 m needs 2.3 m).
    t = build_trace(record(geo, Prompt("A1", 2.4, clearance_cm=20)), geo, None)
    assert t["case"] == "moved" and "less than 20 cm" in t["text"] and "Nearest spot with 20 cm clearance" in t["text"]
    # Target on the box, beyond the tolerance: no valid waypoint; the box is marked where seen.
    t = build_trace(record(geo, Prompt("A1", 2.6, clearance_cm=20)), geo, None)
    assert t["case"] == "no_valid" and "The target is on <ref0>." in t["text"] and t["refs"][0]["px"] is not None
    assert text_of(t).count("an obstacle <points") == 1
    # Outside the image; hidden behind the box.
    assert build_trace(record(geo, Prompt("A1", 0.5)), geo, None)["case"] == "outside"
    t = build_trace(record(geo, Prompt("A1", 3.3)), geo, None)
    assert t["case"] in ("hidden_floor", "hidden_obstacle") and "hidden behind <ref0>" in t["text"]


def test_training_text_parses_back(geo):  # noqa: F811
    for p in (Prompt("A1", 2.2, clearance_cm=20), Prompt("A1", 2.6, clearance_cm=20), Prompt("A1", 3.3)):
        rec = record(geo, p)
        rec["reasoning"] = build_trace(rec, geo, None)
        s = answer_string(rec, 640, 480)
        assert "\nAnswer: " in s
        got = parse_answer(s, 640, 480)
        assert got["type"] == rec["answer"]["type"]
        if got["type"] == "point":  # the waypoint, not the obstacle point in the reasoning
            assert got["px"] == pytest.approx(rec["answer"]["px"], abs=1.0)
    assert parse_answer("Target: 2.00 m ahead.\nNearest obstacle: the sofa", 640, 480) == {"type": "unparsed"}  # cut off


def test_attach_reasoning(tmp_path):
    from msg_data.dataset import attach_reasoning, write_jsonl
    write_jsonl(tmp_path / "r.jsonl", [{"id": "a", "case": "point", "text": "Target: 1.00 m ahead.", "refs": [], "answer": {}}])
    ins = [{"id": "a", "kind": "waypoint"}, {"id": "m", "kind": "measure"}]
    out = attach_reasoning(tmp_path, ins, "r.jsonl")
    assert out[0]["reasoning"]["case"] == "point" and "reasoning" not in out[1] and "reasoning" not in ins[0]
    with pytest.raises(KeyError):
        attach_reasoning(tmp_path, [{"id": "b", "kind": "waypoint"}], "r.jsonl")

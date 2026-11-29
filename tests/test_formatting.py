"""Point codec (copied from the tabletop repo) and the navigation answer formats."""

import numpy as np
import pytest

from msg_data.config import ConfigError, apply_override, parse_override
from msg_model.config import load_train_config
from msg_model.formatting import (
    REFUSALS, answer_string, decode_point, encode_point, format_distance, format_example, parse_answer,
    parse_point, parse_points, point_string, render_prompt,
)


# ------------------------------------------------------------------- copied point codec tests


def test_point_round_trip_within_quantization():
    rng = np.random.default_rng(0)
    for w, h in ((640, 480), (1280, 720)):
        for _ in range(2000):
            px = rng.uniform([-0.5, -0.5], [w - 0.5, h - 0.5])
            back = parse_point(point_string(px, w, h, "waypoint"), w, h)
            assert np.abs(np.array(back) - px).max() < 0.7 * max(w / 640, 1)
    assert encode_point((-0.5, -0.5), 640, 480) == (0, 0)
    assert encode_point((639.5, 479.5), 640, 480) == (1000, 1000)
    assert decode_point(500, 500, 640, 480) == (319.5, 239.5)


def test_point_syntax_matches_molmo():
    assert point_string((234.38, 298.54), 640, 480, "waypoint") == '<points coords="1 1 367 623">waypoint</points>'
    # Coordinates under 100 must be zero-padded, or the model card's regex will not match.
    s = point_string((10.0, 20.0), 640, 480, "waypoint")
    assert s == '<points coords="1 1 016 043">waypoint</points>'
    assert parse_point(s, 640, 480) == pytest.approx((9.74, 20.14))
    assert parse_points('<points coords="1 1 367 623">sofa</points>', 1000, 1000) == [(366.5, 622.5)]
    two = '<points coords="1 1 100 200 2 300 400">x</points>'
    assert len(parse_points(two, 640, 480)) == 2
    assert parse_point("no point here", 640, 480) is None
    assert parse_point("", 640, 480) is None and parse_point(None, 640, 480) is None


# ---------------------------------------------------------------------- navigation answers


def _ins(answer, text="Place a waypoint 1 m ahead.", **kw):
    return dict({"id": "x", "text": text, "answer": answer}, **kw)


def test_answer_strings():
    assert answer_string(_ins({"type": "point", "px": [234.38, 298.54]}), 640, 480) == \
        '<points coords="1 1 367 623">waypoint</points>'
    assert answer_string(_ins({"type": "refusal", "reason": "no_valid_waypoint"}), 640, 480) == "No valid waypoint."
    assert answer_string(_ins({"type": "refusal", "reason": "not_visible"}), 640, 480) == "Target not visible."
    assert answer_string(_ins({"type": "distance", "value_m": 0.849}), 640, 480) == "0.85 m"
    assert format_distance(2) == "2.00 m" and format_distance(0.1) == "0.10 m"
    with pytest.raises(ValueError):
        answer_string(_ins({"type": "refusal", "reason": "too_far"}), 640, 480)
    with pytest.raises(ValueError):
        answer_string(_ins({"type": "trace"}), 640, 480)


def test_every_answer_parses_back_to_itself():
    answers = [{"type": "point", "px": [100.0, 400.0]}, {"type": "distance", "value_m": 3.25}] + \
        [{"type": "refusal", "reason": r} for r in REFUSALS]
    for ans in answers:
        got = parse_answer(answer_string(_ins(ans), 640, 480), 640, 480)
        assert got["type"] == ans["type"]
        if ans["type"] == "point":
            assert np.allclose(got["px"], ans["px"], atol=0.7)
        elif ans["type"] == "refusal":
            assert got["reason"] == ans["reason"]
        else:
            assert got["value_m"] == ans["value_m"]


def test_parse_answer_rules():
    # Refusals: case, spacing and the final full stop are ignored; anything else is not a refusal.
    assert parse_answer("  no valid   WAYPOINT ", 640, 480) == {"type": "refusal", "reason": "no_valid_waypoint"}
    assert parse_answer("Target not visible", 640, 480) == {"type": "refusal", "reason": "not_visible"}
    assert parse_answer("There are none.", 640, 480) == {"type": "unparsed"}
    # A point anywhere wins over other content.
    assert parse_answer('Here: <points coords="1 1 500 500">waypoint</points>', 640, 480)["type"] == "point"
    # Distances: "<number> m", first one; "cm" is not metres.
    assert parse_answer("About 1.5 m.", 640, 480) == {"type": "distance", "value_m": 1.5}
    assert parse_answer("85 cm", 640, 480) == {"type": "unparsed"}
    assert parse_answer("", 640, 480) == {"type": "unparsed"} and parse_answer(None, 640, 480) == {"type": "unparsed"}


def test_prompt_anchor_placeholder():
    qa = _ins({"type": "distance", "value_m": 0.4}, text="How far is <point> from the nearest obstacle?",
              anchor={"px": [263.18, 257.74]})
    messages, answer = format_example(qa, image=None, width=640, height=480)
    assert messages[0]["content"][1]["text"] == \
        'How far is <points coords="1 1 412 538">point</points> from the nearest obstacle?'
    assert answer == "0.40 m" and messages[0]["content"][0]["type"] == "image"
    assert render_prompt(_ins({"type": "point", "px": [1, 1]}), 640, 480) == "Place a waypoint 1 m ahead."
    with pytest.raises(ValueError):
        render_prompt(_ins({"type": "point", "px": [1, 1]}, text="Go to <point>"), 640, 480)
    two = _ins({"type": "distance", "value_m": 1.2}, text="How far apart are <point> and <point2>?",
               anchor={"px": [263.18, 257.74], "px2": [10.0, 20.0]})
    assert render_prompt(two, 640, 480) == \
        'How far apart are <points coords="1 1 412 538">point</points> and <points coords="1 1 016 043">point</points>?'
    with pytest.raises(ValueError):
        render_prompt(_ins({"type": "distance", "value_m": 1.0}, text="<point> to <point2>", anchor={"px": [1, 1]}), 640, 480)


# ---------------------------------------------------------------------------- config helpers


def test_config_overrides_and_unknown_keys():
    assert parse_override("train.steps=10") == (["train", "steps"], 10)
    data = {}
    apply_override(data, ["optim", "lora_lr"], 2e-4)
    assert data == {"optim": {"lora_lr": 2e-4}}
    cfg = load_train_config("configs/train_v0.toml", ["train.steps=10", "val.every=0"])
    assert cfg.train.steps == 10 and cfg.val.every == 0 and cfg.lora.rank == 32
    with pytest.raises(ConfigError, match="unknown key"):
        load_train_config(None, ["train.stepz=1"])
    with pytest.raises(ConfigError, match="expected an integer"):
        load_train_config(None, ["train.steps=1.5"])

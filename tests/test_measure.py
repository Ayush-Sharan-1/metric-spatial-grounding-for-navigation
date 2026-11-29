"""Measuring questions (``msg_data.measure``) on the analytic scene of test_geometry (floor + one
box at x 2.5-3.0, y -0.3-0.4, 60 cm tall)."""

import numpy as np
import pytest

from msg_data.measure import free_ahead, make_question, view_questions
from test_geometry import view  # noqa: F401  (fixture)
from test_labels import geo  # noqa: F401  (fixture)


def test_free_ahead(geo):  # noqa: F811
    assert free_ahead(geo) == pytest.approx(2.5, abs=0.02)  # the box's front face, straight ahead
    text, value, anchor, _ = make_question("free_ahead", geo, np.random.default_rng(0))
    assert value == pytest.approx(2.5, abs=0.02) and anchor is None and "<point>" not in text


def test_point_questions(geo):  # noqa: F811
    rng = np.random.default_rng(1)
    for _ in range(5):
        text, value, anchor, det = make_question("clearance", geo, rng)
        r, c = geo.grid.cell_of(np.array(det["xy"]))
        assert "<point>" in text and value == pytest.approx(geo.clearance[r, c]) and geo.free[r, c]
        assert geo.project(np.array(det["xy"])) == pytest.approx(tuple(anchor["px"]))
        text, value, anchor, det = make_question("distance", geo, rng)
        assert value == pytest.approx(np.hypot(*det["xy"])) and set(anchor) == {"px"}
        text, value, anchor, det = make_question("point_gap", geo, rng)
        a, b = np.array(det["xy"]), np.array(det["xy2"])
        assert "<point>" in text and "<point2>" in text and value == pytest.approx(np.linalg.norm(a - b))
        assert 0.3 <= value <= 4.0
        for xy, key in ((a, "px"), (b, "px2")):
            r, c = geo.grid.cell_of(xy)
            assert geo.free[r, c] and geo.project(xy) == pytest.approx(tuple(anchor[key]))
    counts = {"clearance": 0, "distance": 0, "free_ahead": 0, "point_gap": 0}
    qs = view_questions(geo, rng, n=4, counts=counts)
    assert len(qs) == 4 and {q[0] for q in qs} == set(counts) and sum(counts.values()) == 4

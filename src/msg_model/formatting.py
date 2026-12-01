"""Molmo2 point syntax, answer strings and output parsing for navigation. Pure Python.

Point text: ``<points coords="1 1 367 623">waypoint</points>``: image index, point index, then
x and y in thousandths of the image width and height. Molmo maps x as x / 1000 * W with 0
and W at the image edges; our pixels are OpenCV pixel centres, hence the half-pixel shift.
The regexes are the ones in the Molmo2 model card. POINTS_REGEX needs 3 or 4 digits per
coordinate, so coordinates are zero-padded ("037").

An answer is one of (see docs/DECISIONS.md for the instruction record):

- ``{"type": "point", "px": [u, v]}``          -> ``<points coords="1 1 x y">waypoint</points>``
- ``{"type": "refusal", "reason": "no_valid_waypoint"}`` -> ``No valid waypoint.``
- ``{"type": "refusal", "reason": "not_visible"}``       -> ``Target not visible.``
- ``{"type": "distance", "value_m": 0.85}``    -> ``0.85 m`` (auxiliary metric QA)
"""

from __future__ import annotations

import re

COORD_REGEX = re.compile(r"<(?:points|tracks).*? coords=\"([0-9\t:;, .]+)\"/?>")
FRAME_REGEX = re.compile(r"(?:^|\t|:|,|;)([0-9\.]+) ([0-9\. ]+)")
POINTS_REGEX = re.compile(r"([0-9]+) ([0-9]{3,4}) ([0-9]{3,4})")
DISTANCE_REGEX = re.compile(r"(?<![0-9.])([0-9]+(?:\.[0-9]+)?)\s*m\b")

POINT_PLACEHOLDER = "<point>"
POINT2_PLACEHOLDER = "<point2>"  # a second marked point (anchor["px2"]), e.g. "How far apart are <point> and <point2>?"
ANCHOR_LABEL = "point"
WAYPOINT_LABEL = "waypoint"

REFUSALS = {
    "no_valid_waypoint": "No valid waypoint.",
    "not_visible": "Target not visible.",
}


# ------------------------------------------------------------------------------- points


def encode_point(px, width: int, height: int) -> tuple:
    """Pixel-centre coordinates (u, v) -> integer thousandths (x, y), clamped to [0, 1000]."""
    x = round(1000.0 * (float(px[0]) + 0.5) / width)
    y = round(1000.0 * (float(px[1]) + 0.5) / height)
    return min(max(x, 0), 1000), min(max(y, 0), 1000)


def decode_point(x: float, y: float, width: int, height: int) -> tuple:
    """Thousandths (x, y) -> pixel-centre coordinates (u, v)."""
    return x * width / 1000.0 - 0.5, y * height / 1000.0 - 0.5


def point_string(px, width: int, height: int, label: str, image_idx: int = 1, point_idx: int = 1) -> str:
    x, y = encode_point(px, width, height)
    return f'<points coords="{image_idx} {point_idx} {x:03d} {y:03d}">{label}</points>'


def parse_points(text: str, width: int, height: int) -> list:
    """All points in a model output as pixel-centre (u, v) tuples, in order of appearance."""
    out = []
    for coord in COORD_REGEX.finditer(text or ""):
        for grp in FRAME_REGEX.finditer(coord.group(1)):
            for m in POINTS_REGEX.finditer(grp.group(2)):
                x, y = float(m.group(2)), float(m.group(3))
                if 0 <= x <= 1000 and 0 <= y <= 1000:
                    out.append(decode_point(x, y, width, height))
    return out


def parse_point(text: str, width: int, height: int):
    """The first point of a model output, or None if there is none."""
    pts = parse_points(text, width, height)
    return pts[0] if pts else None


# ------------------------------------------------------------------------------ answers


def format_distance(value_m: float) -> str:
    return f"{float(value_m):.2f} m"


ANSWER_MARK = "Answer:"  # in reasoning outputs, the answer follows the last one
REASONING_START = "Target:"  # reasoning outputs begin with the target sentence (msg_data.reasoning)


def answer_string(instruction: dict, width: int, height: int) -> str:
    """The training target text for an instruction's answer. With a ``reasoning`` trace
    (``msg_data.reasoning``), the rendered reasoning, then "Answer: " and the answer."""
    base = _base_answer(instruction, width, height)
    trace = instruction.get("reasoning")
    if trace is None:
        return base
    from msg_data.reasoning import render_trace
    text = render_trace(trace, lambda px, label: point_string(px, width, height, label))
    return f"{text}\n{ANSWER_MARK} {base}"


def _base_answer(instruction: dict, width: int, height: int) -> str:
    ans = instruction["answer"]
    kind = ans["type"]
    if kind == "point":
        return point_string(ans["px"], width, height, WAYPOINT_LABEL)
    if kind == "refusal":
        if ans["reason"] not in REFUSALS:
            raise ValueError(f"unknown refusal reason {ans['reason']!r}")
        return REFUSALS[ans["reason"]]
    if kind == "distance":
        return format_distance(ans["value_m"])
    raise ValueError(f"unknown answer type {kind!r}")


def _norm(text: str) -> str:
    """Lower case, single spaces, no trailing full stop."""
    return " ".join((text or "").strip().lower().split()).rstrip(".")


def parse_answer(text: str, width: int, height: int) -> dict:
    """Model output -> an answer dict of the same shape as the labels, or ``{"type": "unparsed"}``.

    Order: a point anywhere in the output wins; then an exact refusal sentence (case, spacing
    and the final full stop ignored); then the first "<number> m" distance. Callers keep the
    raw text, so this rule can be revisited without re-decoding.

    Reasoning outputs: only the text after the last "Answer:" is read (the reasoning has its own
    obstacle points); one that starts the reasoning but has no "Answer:" (e.g. cut off) is unparsed.
    """
    if text and ANSWER_MARK in text:
        text = text.rsplit(ANSWER_MARK, 1)[1]
    elif text and text.lstrip().startswith(REASONING_START):
        return {"type": "unparsed"}
    px = parse_point(text, width, height)
    if px is not None:
        return {"type": "point", "px": [float(px[0]), float(px[1])]}
    norm = _norm(text)
    for reason, sentence in REFUSALS.items():
        if norm == _norm(sentence):
            return {"type": "refusal", "reason": reason}
    m = DISTANCE_REGEX.search(text or "")
    if m:
        return {"type": "distance", "value_m": float(m.group(1))}
    return {"type": "unparsed"}


# ------------------------------------------------------------------------------ prompts


def render_prompt(instruction: dict, width: int, height: int) -> str:
    """The user text: the instruction, with its anchor placeholders (if any) in point syntax:
    ``<point>`` from ``anchor["px"]``, ``<point2>`` from ``anchor["px2"]``."""
    text = instruction["text"]
    for ph, key in ((POINT2_PLACEHOLDER, "px2"), (POINT_PLACEHOLDER, "px")):
        if ph in text:
            anchor = instruction.get("anchor") or {}
            if key not in anchor:
                raise ValueError(f"instruction {instruction.get('id')!r} has a {ph} but no anchor {key}")
            text = text.replace(ph, point_string(anchor[key], width, height, ANCHOR_LABEL))
    return text


def format_example(instruction: dict, image, width: int | None = None, height: int | None = None):
    """(messages, answer_str) for one instruction. Used by training, zero-shot and inference.

    ``image`` is whatever the processor accepts (a PIL image); width/height default to its size.
    """
    if width is None or height is None:
        width, height = image.size
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": render_prompt(instruction, width, height)},
            ],
        }
    ]
    return messages, answer_string(instruction, width, height)

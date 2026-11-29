"""Collect ``<run>/eval/*/summary_<split>.json`` into one markdown table.

    conda run -n msg-nav python scripts/results_table.py --run /mnt/e/.../runs/v0 --split val

Writes ``<run>/eval/results_<split>.md`` and prints it. The "oracle" row (the labels scored as
predictions, ``scripts/evaluate.py --oracle``) is the ceiling: at tolerances stricter than the
training one even the labels miss, because the nearest valid spot can be further away.
"""

import argparse
import json
from pathlib import Path


def pct(v):
    return "-" if v is None else f"{100 * v:.1f}"


def cm(stats):
    return "-" if not stats or not stats.get("n") else f"{100 * stats['median']:.0f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True)
    args = ap.parse_args()
    ev = Path(args.run) / "eval"
    rows = []
    for f in sorted(ev.glob(f"*/summary_{args.split}.json")):
        name = f.parent.name
        rows.append((0 if name == "oracle" else 1, name, json.loads(f.read_text())))
    rows.sort()
    head = ["model", "n", "parsed %", "success % (train tol)", "@10 cm", "@20 cm", "@10%", "success when pointed %",
            "refusal prec %", "refusal recall %", "false accept %", "false refusal %", "not-visible P/R %",
            "no-valid P/R %", "miss: to region cm", "miss: to named cm"]
    lines = [f"Split: {args.split}. Success = point in the valid region within the tolerance, over all feasible cases "
             "(refusals and unparsed count as failures) unless noted. Miss distances are medians over wrong points.", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for _, name, s in rows:
        pa = s["pointing_all_feasible"]
        lines.append("| " + " | ".join([
            "labels (ceiling)" if name == "oracle" else name, str(s["n"]), pct(s["parse_rate"]), pct(pa["train"]),
            pct(pa["10cm"]), pct(pa["20cm"]), pct(pa["10%"]), pct(s["pointing_when_pointed"]["train"]),
            pct(s["refusal_precision"]), pct(s["refusal_recall"]), pct(s["false_acceptance_rate"]),
            pct(s["false_refusal_rate"]), f"{pct(s['not_visible_precision'])} / {pct(s['not_visible_recall'])}",
            f"{pct(s['no_valid_waypoint_precision'])} / {pct(s['no_valid_waypoint_recall'])}",
            cm(s["miss_dist_region_m"]), cm(s["miss_dist_named_m"])]) + " |")
    text = "\n".join(lines) + "\n"
    (ev / f"results_{args.split}.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

"""A browsable gallery of a model's test results, grouped by outcome (local HTML; renders stay local).

    conda run -n msg-nav python scripts/results_gallery.py --run /mnt/e/.../runs/v0 \\
        [--model sft_a4_measure] [--compare sft_a3] [--split test] [--n 12] [--seed 0]

Reads ``<run>/eval/<model>/judged_<split>.jsonl`` and ``predictions_<split>.jsonl`` (and the same
for ``--compare``), draws each picked example and writes ``<run>/inspect/gallery_<model>_<split>/``
with ``index.html`` and ``img/``. Per image: green dots = floor where a waypoint would be correct
(valid floor within the tolerance), cyan ring = the tolerance around the named spot, magenta
cross = the named spot, white ring = the label's answer, filled dot = the model's point (green
right, red wrong), and for refusals a badge with the sentence. InteriorGS renders: keep local
(no redistribution).
"""

import argparse
import html
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from msg_data import geometry as G
from msg_data.data_config import load_data_config
from msg_data.dataset import read_png
from msg_data.interiorgs.view_geometry import view_geometry
from msg_data.labels import LabelGeometry, Prompt

GREEN, RED, CYAN, MAGENTA, WHITE = (40, 220, 80), (255, 50, 50), (0, 220, 255), (255, 0, 255), (255, 255, 255)
VALID = (0, 120, 30)  # valid-floor dots: dark green, nearly opaque (the light one was hard to see on pale floors)
REFUSAL_TEXT = {"no_valid_waypoint": "No valid waypoint.", "not_visible": "Target not visible."}


# ----------------------------------------------------------------------------- categories


def categories(rows: dict, recs: dict, cmp_rows: dict | None) -> list:
    """(key, title, plain-words description, filter) per gallery section, in page order."""
    def moved(r):
        return float(recs[r["id"]]["label"].get("moved_m") or 0) > 0

    def tol_ok(r):
        return r["success"]["train"] or (r.get("dist_named_m") is not None and
                                        r["dist_named_m"] <= max(0.1, 0.1 * r["named_distance_m"]) + 1e-9)

    def reason(r):
        return recs[r["id"]]["answer"].get("reason")

    cats = [
        ("good_clear", "Correct: points with a clearance request", "The instruction asks for clearance from obstacles, and the model's point is on valid floor within the tolerance.",
         lambda r: r["outcome"] == "correct_point" and r["clearance_cm"]),
        ("good_far", "Correct: far targets (3 m or more)", "Correct points at least 3 m away, where one floor pixel covers several centimetres.",
         lambda r: r["outcome"] == "correct_point" and r["named_distance_m"] >= 3.0),
        ("good_moved", "Correct: the named spot itself was blocked", "The exact spot is invalid (an obstacle, too little clearance or partly hidden), but a valid spot exists within the tolerance, and the model found it.",
         lambda r: r["outcome"] == "correct_point" and moved(r)),
        ("good_novalid", "Correct refusals: \"No valid waypoint\"", "No valid floor exists within the tolerance, and the model refused.",
         lambda r: r["outcome"] == "correct_refusal" and r["gold"] == "no_valid_waypoint"),
        ("good_notvis", "Correct refusals: \"Target not visible\"", "The spot is hidden or outside the image, and the model refused.",
         lambda r: r["outcome"] == "correct_refusal" and r["gold"] == "not_visible"),
        ("fa_novalid", "Missed refusals: pointed where there is no valid waypoint", "Refusal recall failures (unsafe): the label is \"No valid waypoint\", but the model gave a point.",
         lambda r: r["outcome"] == "false_acceptance" and r["gold"] == "no_valid_waypoint"),
        ("fa_notvis", "Missed refusals: pointed at a hidden target", "Refusal recall failures (unsafe): the label is \"Target not visible\", but the model gave a point.",
         lambda r: r["outcome"] == "false_acceptance" and r["gold"] == "not_visible"),
        ("fr_novalid", "Wrong refusals: said \"No valid waypoint\" when a point was possible", "Refusal precision failures (too cautious): valid floor existed within the tolerance.",
         lambda r: r["outcome"] == "false_refusal" and r["pred"] == "no_valid_waypoint"),
        ("fr_notvis", "Wrong refusals: said \"Target not visible\" when a point was possible", "Refusal precision failures (too cautious): the spot was visible and valid floor existed.",
         lambda r: r["outcome"] == "false_refusal" and r["pred"] == "not_visible"),
        ("wrong_reason", "Right to refuse, wrong reason", "Counted as correct overall, but the model gave the other refusal sentence.",
         lambda r: r["outcome"] == "correct_refusal" and r["pred"] != r["gold"]),
        ("wp_obstacle", "Wrong points: on an obstacle", "The model's point lands on a spot occupied by furniture or a wall.",
         lambda r: r["outcome"] == "wrong_point" and r["cell"] == "obstacle"),
        ("wp_clearance", "Wrong points: free floor, too little clearance", "On free floor near the target, but closer to an obstacle than the instruction allows.",
         lambda r: r["outcome"] == "wrong_point" and r["cell"] == "free" and (r.get("clearance_shortfall_m") or 0) > 0),
        ("wp_far", "Wrong points: free floor, outside the tolerance", "Valid floor, but too far from the named spot (distance or direction misjudged).",
         lambda r: r["outcome"] == "wrong_point" and r["cell"] == "free" and not (r.get("clearance_shortfall_m") or 0) > 0 and not tol_ok(r)),
        ("wp_hiddenpart", "Wrong points: right place, but its surroundings are partly hidden", "Near the target with enough clearance, but too much of the floor around it is hidden to confirm the clearance.",
         lambda r: r["outcome"] == "wrong_point" and r["cell"] == "free" and not (r.get("clearance_shortfall_m") or 0) > 0 and tol_ok(r)),
        ("wp_hidden", "Wrong points: on hidden floor", "The point lands on floor the camera cannot see (behind something).",
         lambda r: r["outcome"] == "wrong_point" and r["cell"] in ("hidden", "outside_grid", "above_horizon")),
    ]
    if cmp_rows:
        cats.append(("xyz_fixed", "Where depth (XYZ) fixed it", "The image-only model (A3) got these wrong; the image + XYZ model got them right. Its answer is shown; A3's point, if any, is the orange dot.",
                     lambda r: r["outcome"] in ("correct_point", "correct_refusal") and cmp_rows.get(r["id"], {}).get("outcome") not in ("correct_point", "correct_refusal", None)))
    _ = reason
    return cats


# ----------------------------------------------------------------------------- drawing


def project_many(geo: LabelGeometry, xy: np.ndarray):
    """Robot-frame floor points (N, 2) -> pixel (N, 2) and an in-image mask."""
    pts = np.concatenate([xy, np.zeros((len(xy), 1))], 1)
    pc = G.transform(pts, geo._T_cam_robot)
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = geo.K[0, 0] * pc[:, 0] / z + geo.K[0, 2]
        v = geo.K[1, 1] * pc[:, 1] / z + geo.K[1, 2]
    ok = (z > 1e-6) & (u >= 0) & (u < geo.width) & (v >= 0) & (v < geo.height)
    return np.stack([u, v], 1), ok


def draw(run, cfg, rec, judged, pred, cmp_pred, font, cache):
    view = rec["view"]
    if view not in cache:
        vg = view_geometry(run / view, cfg, cache_dir=run / "cache" / "geometry")
        cache.clear()
        cache[view] = LabelGeometry.from_view_geometry(vg, max_unseen_frac=cfg.labels.max_unseen_frac,
                                                       bottom_edge_free=cfg.labels.bottom_edge_free)
    geo = cache[view]
    p = Prompt(**{k: v for k, v in rec["prompt"].items() if k in ("type", "distance_m", "side_cm", "angle_deg", "clearance_cm")})
    nominal = np.asarray(p.nominal_xy(), dtype=np.float64)
    tol = float(rec["label"]["tolerance_m"])
    img = Image.fromarray(read_png(run / view / "rgb.png")).convert("RGB")
    over = Image.new("RGBA", img.size, (0, 0, 0, 0))
    do = ImageDraw.Draw(over)
    # valid region: valid cells within the tolerance
    rr, cc, ctr, inside = geo._window(nominal, tol)
    ok = inside & geo.valid(p.clearance_m())[rr, cc]
    if ok.any():
        uv, vis = project_many(geo, ctr[ok])
        for u, v in uv[vis]:
            do.ellipse([u - 2.5, v - 2.5, u + 2.5, v + 2.5], fill=VALID + (215,))
    img = Image.alpha_composite(img.convert("RGBA"), over).convert("RGB")
    d = ImageDraw.Draw(img)
    # tolerance ring and named spot
    ring = nominal[None] + tol * np.stack([np.cos(t := np.linspace(0, 2 * math.pi, 73)), np.sin(t)], 1)
    uv, vis = project_many(geo, ring)
    for i in range(len(uv) - 1):
        if vis[i] and vis[i + 1]:
            d.line([tuple(uv[i]), tuple(uv[i + 1])], fill=CYAN, width=2)
    c = geo.project(nominal)
    if c is not None:
        d.line([c[0] - 7, c[1] - 7, c[0] + 7, c[1] + 7], fill=MAGENTA, width=3)
        d.line([c[0] - 7, c[1] + 7, c[0] + 7, c[1] - 7], fill=MAGENTA, width=3)
    # label answer
    if rec["answer"]["type"] == "point":
        u, v = rec["answer"]["px"]
        d.ellipse([u - 9, v - 9, u + 9, v + 9], outline=WHITE, width=3)
    # comparison model's point
    if cmp_pred and cmp_pred.get("type") == "point":
        u, v = cmp_pred["px"]
        d.ellipse([u - 6, v - 6, u + 6, v + 6], fill=(255, 150, 0), outline="black")
    # model answer
    good = judged["outcome"] in ("correct_point", "correct_refusal")
    if pred.get("type") == "point":
        u, v = pred["px"]
        d.ellipse([u - 7, v - 7, u + 7, v + 7], fill=GREEN if good else RED, outline="black", width=2)
    elif pred.get("type") == "refusal":
        text = REFUSAL_TEXT.get(pred.get("reason"), "refusal")
        w = d.textlength(text, font=font)
        d.rectangle([8, 8, 20 + w, 34], fill=(20, 20, 20))
        d.text((14, 11), text, fill=GREEN if good else RED, font=font)
    return img


# ----------------------------------------------------------------------------- page


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
:root {{ --bg:#f6f5f2; --card:#fff; --ink:#1d1d1f; --muted:#6b6b70; --line:#e4e2dc; --good:#1f9d4c; --bad:#d83a3a; --accent:#2b6cb0; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141416; --card:#1e1e21; --ink:#ececef; --muted:#a0a0a8; --line:#2d2d31; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif; background:var(--bg); color:var(--ink); }}
header {{ padding:28px 32px 8px; max-width:1500px; margin:auto; }}
h1 {{ font-size:24px; margin:0 0 6px; }}
.sub {{ color:var(--muted); margin:0 0 16px; max-width:900px; }}
.legend {{ display:flex; flex-wrap:wrap; gap:14px 22px; font-size:13px; color:var(--muted); margin:6px 0 4px; }}
.legend span b {{ display:inline-block; width:12px; height:12px; border-radius:50%; margin-right:6px; vertical-align:-1px; }}
nav {{ position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); }}
nav .in {{ max-width:1500px; margin:auto; padding:10px 32px; display:flex; gap:8px; flex-wrap:wrap; }}
nav a {{ text-decoration:none; color:var(--ink); font-size:13px; padding:4px 10px; border-radius:999px; border:1px solid var(--line); background:var(--card); }}
nav a.g {{ border-color:color-mix(in srgb, var(--good) 45%, var(--line)); }}
nav a.b {{ border-color:color-mix(in srgb, var(--bad) 45%, var(--line)); }}
nav a .n {{ color:var(--muted); margin-left:4px; }}
main {{ max-width:1500px; margin:auto; padding:8px 32px 60px; }}
.group {{ font-size:13px; letter-spacing:.06em; text-transform:uppercase; color:var(--muted); margin:34px 0 0; }}
section {{ margin-top:22px; scroll-margin-top:64px; }}
section h2 {{ font-size:19px; margin:0 0 2px; }}
section h2 .count {{ font-weight:400; color:var(--muted); font-size:15px; margin-left:6px; }}
section p.desc {{ margin:0 0 12px; color:var(--muted); max-width:900px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(330px,1fr)); gap:14px; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; }}
.card img {{ width:100%; display:block; aspect-ratio:4/3; object-fit:cover; cursor:zoom-in; }}
.cap {{ padding:9px 11px 11px; font-size:13px; }}
.cap .ins {{ font-weight:600; margin-bottom:4px; }}
.cap .row {{ color:var(--muted); }}
.cap .row b {{ color:var(--ink); font-weight:500; }}
.cap .out {{ font-family:ui-monospace,Menlo,monospace; font-size:12px; color:var(--muted); word-break:break-all; margin-top:3px; }}
.tag {{ display:inline-block; font-size:11px; padding:1px 7px; border-radius:999px; margin-right:4px; }}
.tag.g {{ background:color-mix(in srgb, var(--good) 16%, transparent); color:var(--good); }}
.tag.b {{ background:color-mix(in srgb, var(--bad) 16%, transparent); color:var(--bad); }}
dialog {{ border:none; padding:0; background:transparent; max-width:96vw; }}
dialog img {{ max-width:96vw; max-height:92vh; border-radius:8px; }}
dialog::backdrop {{ background:rgba(0,0,0,.8); }}
</style></head><body>
<header>
<h1>{title}</h1>
<p class="sub">{subtitle}</p>
<div class="legend">
<span><b style="background:#00781e"></b>valid floor (a point here is correct)</span>
<span><b style="border:2px solid #00dcff;background:none"></b>tolerance ring around the named spot</span>
<span><b style="background:#ff00ff;border-radius:2px"></b>named spot (×)</span>
<span><b style="border:2px solid #aaa;background:none"></b>label's answer (white ring)</span>
<span><b style="background:#28dc50"></b>/<b style="background:#ff3232;margin-left:4px"></b>model's point: right / wrong</span>
{cmp_legend}
</div>
</header>
<nav><div class="in">{nav}</div></nav>
<main>{sections}</main>
<dialog id="z" onclick="this.close()"><img id="zi" alt=""></dialog>
<script>
document.querySelectorAll('.card img').forEach(i => i.addEventListener('click', () => {{
  document.getElementById('zi').src = i.src; document.getElementById('z').showModal(); }}));
</script>
</body></html>"""


def card(img_rel, rec, judged, raw, good):
    p = rec["prompt"]
    gold = rec["answer"]
    gold_txt = "point" if gold["type"] == "point" else REFUSAL_TEXT[gold["reason"]]
    bits = [f"distance {judged['named_distance_m']:.2f} m"]
    if judged.get("dist_named_m") is not None:
        bits.append(f"model point {100 * judged['dist_named_m']:.0f} cm from named spot")
    if judged.get("dist_region_m"):
        bits.append(f"{100 * judged['dist_region_m']:.0f} cm from valid floor")
    if judged.get("clearance_shortfall_m"):
        bits.append(f"{100 * judged['clearance_shortfall_m']:.0f} cm short of clearance")
    tag = '<span class="tag g">right</span>' if good else '<span class="tag b">wrong</span>'
    _ = p
    return (f'<div class="card"><img loading="lazy" src="{img_rel}" alt="{html.escape(rec["id"])}">'
            f'<div class="cap"><div class="ins">{html.escape(rec["text"])}</div>'
            f'<div class="row">{tag}label: <b>{html.escape(gold_txt)}</b> · {html.escape(" · ".join(bits))}</div>'
            f'<div class="out">{html.escape((raw or "")[:160])}</div>'
            f'<div class="row" style="font-size:11px">{html.escape(rec["id"])}</div></div></div>')


# ----------------------------------------------------------------------------- artifact page

ART = """<title>Waypoint test results</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter+Tight:wght@600;700&family=Inter:wght@400;500;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a results report for one researcher
   IDEA a transit-authority performance board: headline finding, figures, one ruled breakdown
   PICTURE outcome breakdown of all 4,932 test cases, one bar per category, linked to its gallery
   COLOUR deep green first screen, white below; lime-white for right, coral for wrong
   TYPE Inter Tight 700 display + Inter text
   LAYOUT laptop: finding + figures left, breakdown right; phone: stacked, breakdown under figures */
:root{{color-scheme:light dark;--bg:light-dark(#ffffff,#101412);--ink:light-dark(#14201c,#e9efec);--muted:light-dark(#5b6b65,#9fb0a9);--line:light-dark(#e1e7e4,#26302c);--card:light-dark(#ffffff,#171d1a);--hero:#00463c;--heroink:#f3faf5;--lime:#e6f5c8;--good:light-dark(#1d8a4b,#6fd39a);--bad:light-dark(#d9473a,#ff8a78);--coral:#ff6f59}}
:root[data-theme=light]{{color-scheme:light}}:root[data-theme=dark]{{color-scheme:dark}}
*{{box-sizing:border-box;min-width:0}}
body{{background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip;margin:0}}
.band{{padding-block:clamp(26px,4vw,56px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}}
.wrap{{max-width:1240px;margin:0 auto}}
.hero{{background:var(--hero);color:var(--heroink);margin-top:calc(-1*env(safe-area-inset-top,0px));padding-top:calc(env(safe-area-inset-top,0px) + 2.6rem)}}
.hero .wrap{{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,6fr);gap:clamp(24px,4vw,56px);align-items:start}}
h1{{font:700 clamp(30px,3.6vw,46px)/1.06 "Inter Tight",Inter,sans-serif;letter-spacing:-.02em;margin:0 0 14px}}
.lede{{color:#c9ddd3;margin:0 0 22px;max-width:52ch}}
.figs{{display:grid;grid-template-columns:repeat(auto-fit,minmax(9em,1fr));gap:18px 22px;border-top:1px solid #2d6a5e;padding-top:18px}}
.fig b{{display:block;font:700 clamp(28px,3vw,38px)/1 "Inter Tight",Inter,sans-serif;color:var(--lime);white-space:nowrap}}
.fig span{{font-size:13px;color:#c9ddd3}}
.cmp{{margin-top:20px;font-size:14px;color:#c9ddd3}}
.cmp b{{color:var(--heroink);font-weight:600}}
.bd h2{{font:600 15px/1.3 Inter,sans-serif;margin:0 0 10px;color:var(--heroink)}}
.row{{display:grid;grid-template-columns:minmax(0,1fr) 5.2em;gap:10px;align-items:center;padding:3px 0;color:var(--heroink);text-decoration:none;font-size:14px}}
.row:hover .lab{{text-decoration:underline}}
.row .lab{{display:flex;flex-direction:column;gap:3px}}
.row .bar{{height:9px;border-radius:2px;background:var(--lime)}}
.row.w .bar{{background:var(--coral)}}
.row .n{{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap;color:#c9ddd3}}
.grp{{font-size:13px;color:#9cc4b5;margin:12px 0 2px}}
.legend{{display:flex;flex-wrap:wrap;gap:8px 20px;font-size:14px;color:var(--muted);margin:0}}
.legend i{{display:inline-block;width:12px;height:12px;border-radius:50%;margin-right:6px;vertical-align:-1px}}
nav{{position:sticky;top:env(safe-area-inset-top,0px);z-index:4;background:var(--bg);border-bottom:1px solid var(--line)}}
body::before{{content:"";position:fixed;top:0;left:0;right:0;height:env(safe-area-inset-top,0px);background:var(--bg);z-index:5}}
nav .wrap{{display:flex;gap:8px;overflow-x:auto;padding:10px 0;scrollbar-width:thin}}
nav a{{flex:none;font-size:13px;color:var(--ink);text-decoration:none;padding:5px 11px;border-radius:999px;border:1px solid var(--line);white-space:nowrap}}
nav a.w{{border-color:color-mix(in srgb,var(--bad) 40%,var(--line))}}
nav a.r{{border-color:color-mix(in srgb,var(--good) 40%,var(--line))}}
.gh{{font:700 24px/1.2 "Inter Tight",Inter,sans-serif;margin:30px 0 0;letter-spacing:-.01em}}
section{{margin-top:22px;scroll-margin-top:70px}}
section h3{{font-size:18px;margin:0}}
section h3 small{{font-weight:400;color:var(--muted);font-size:14px;margin-left:8px;white-space:nowrap}}
section p{{margin:2px 0 12px;color:var(--muted);max-width:75ch}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,300px),1fr));gap:14px}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:8px;overflow:hidden;position:relative}}
.num{{position:absolute;top:8px;right:8px;background:rgba(10,20,16,.86);color:#fff;font:700 15px/1 "Inter Tight",Inter,sans-serif;padding:6px 9px;border-radius:6px;pointer-events:none}}
.cap .id{{font:12px/1.4 ui-monospace,Menlo,monospace;color:var(--muted);margin-top:4px}}
dialog p{{color:#fff;font:600 16px/1.3 Inter,sans-serif;margin:8px 2px 0}}
.card img{{width:100%;display:block;aspect-ratio:4/3;object-fit:cover;cursor:zoom-in}}
.cap{{padding:9px 11px 11px;font-size:13px}}
.cap .ins{{font-size:14px;font-weight:600;margin-bottom:4px}}
.cap .m{{color:var(--muted)}}
.cap .m b{{color:var(--ink);font-weight:500}}
.cap code{{display:block;font:12px/1.4 ui-monospace,Menlo,monospace;color:var(--muted);overflow-wrap:anywhere;margin-top:4px}}
.ok{{color:var(--good);font-weight:600}}.no{{color:var(--bad);font-weight:600}}
dialog{{border:none;padding:0;background:transparent;max-width:96vw}}
dialog img{{max-width:96vw;max-height:90vh;border-radius:6px;display:block}}
dialog::backdrop{{background:rgba(0,0,0,.82)}}
.foot{{color:var(--muted);font-size:13px;border-top:1px solid var(--line);margin-top:40px;padding-top:14px}}
@media(max-width:860px){{.hero .wrap{{grid-template-columns:minmax(0,1fr)}}}}
</style>
<div class="band hero"><div class="wrap">
<div>
<h1>{headline}</h1>
<p class="lede">{lede}</p>
<div class="figs">{figs}</div>
<p class="cmp">{cmp}</p>
</div>
<div class="bd"><h2>Where all {n} test cases went (tap a row for examples)</h2>{rows}</div>
</div></div>
<nav><div class="wrap">{nav}</div></nav>
<div class="band" style="padding-top:20px"><div class="wrap">
<p class="legend"><span><i style="background:#00781e"></i>valid floor (a point here is correct)</span><span><i style="border:2px solid #00b8d9"></i>tolerance ring</span><span><i style="background:#ff00ff;border-radius:2px"></i>named spot</span><span><i style="border:2px solid #999"></i>label's answer</span><span><i style="background:#28dc50"></i><i style="background:#ff3232"></i>model's point, right or wrong</span><span><i style="background:#ff9600"></i>image-only model's point</span></p>
{sections}
<p class="foot">Model: Molmo2-4B with LoRA and the XYZ depth branch, trained with the measuring questions (best val checkpoint, step 3,000). Test split: held-out InteriorGS scenes, rendered views. Examples are drawn at random within each category. InteriorGS renders: non-commercial research use only.</p>
</div></div>
<dialog id="z"><img id="zi" alt=""><p id="zc"></p></dialog>
<script>{{
const d=document.getElementById('z'),zi=document.getElementById('zi');
const zc=document.getElementById('zc');
document.querySelectorAll('.card img').forEach(i=>i.addEventListener('click',()=>{{zi.src=i.src;zi.alt=i.alt;zc.textContent=i.dataset.num+'  ·  '+i.alt;d.showModal();}}));
d.addEventListener('click',()=>d.close());
}}</script>
"""


def write_artifact(out, cats, counts, picks, recs, rows, preds, run, model, compare):
    s = json.loads((run / "eval" / model / "summary_test.json").read_text())
    cmp_s = json.loads((run / "eval" / compare / "summary_test.json").read_text()) if compare else None
    zs = []
    for d in ("zs_4B_bare", "zs_4B_format", "zs_ER_bare", "zs_ER_format"):
        f = run / "eval" / d / "summary_test.json"
        if f.exists():
            zs.append(json.loads(f.read_text())["overall_correct"])
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    n = s["n"]
    figs = "".join(f'<div class="fig"><b>{v}</b><span>{html.escape(t)}</span></div>' for v, t in [
        (pct(s["overall_correct"]), "correct overall"),
        (pct(s["pointing_all_feasible"]["10cm"]), "points within 10 cm"),
        (pct(s["refusal_recall"]), "refusals caught"),
        (pct(s["false_refusal_rate"]), "refused wrongly")])
    lede = (f"Image + XYZ model on {n:,} instructions from scenes it never saw. Almost every request it can serve, it serves; "
            f"the weak spot is spotting the requests it should refuse.")
    cmp = (f"Same task, image only: <b>{pct(cmp_s['overall_correct'])}</b> correct. Best untrained Molmo2: <b>{pct(max(zs))}</b>."
           if cmp_s and zs else "")
    order = [("good", "Right"), ("fa", "Should have refused"), ("fr", "Refused wrongly"), ("wrong", "Refused, wrong reason"),
             ("wp", "Wrong points"), ("xyz", "Image-only wrong, depth model right")]
    biggest = max(counts[k] for k, *_ in cats if not k.startswith("xyz"))
    rows_html, nav, secs = [], [], []
    numbering = []  # (number, id, category) for finding an example the user names
    for g, gname in order:
        keys = [c for c in cats if c[0].split("_")[0] == g]
        if not keys:
            continue
        rows_html.append(f'<div class="grp">{html.escape(gname)}</div>')
        secs.append(f'<h2 class="gh">{html.escape(gname)}</h2>')
        for key, title, desc, _ in keys:
            short = title.split(":", 1)[1].strip() if ":" in title else title
            w = 100 * counts[key] / (biggest if not key.startswith("xyz") else max(biggest, counts[key]))
            cls = "" if g in ("good", "xyz") else " w"
            rows_html.append(f'<a class="row{cls}" href="#{key}"><span class="lab">{html.escape(short)}'
                             f'<span class="bar" style="width:{w:.1f}%"></span></span><span class="n">{counts[key]:,}</span></a>')
            nav.append(f'<a class="{"r" if not cls else "w"}" href="#{key}">{html.escape(short)}</a>')
            cards = []
            for i in picks[key]:
                r, rec = rows[i], recs[i]
                good = r["outcome"] in ("correct_point", "correct_refusal")
                gold = "a point" if rec["answer"]["type"] == "point" else REFUSAL_TEXT[rec["answer"]["reason"]]
                bits = []
                if r.get("dist_named_m") is not None:
                    bits.append(f"{100 * r['dist_named_m']:.0f} cm from the named spot")
                if r.get("clearance_shortfall_m"):
                    bits.append(f"{100 * r['clearance_shortfall_m']:.0f} cm short of the clearance")
                numbering.append((len(numbering) + 1, i, key))
                num = f"#{len(numbering)}"
                cards.append(f'<div class="card"><span class="num">{num}</span>'
                             f'<img loading="lazy" src="img/{html.escape(i)}.jpg" alt="{html.escape(rec["text"])}" data-num="{num}">'
                             f'<div class="cap"><div class="ins">{html.escape(rec["text"])}</div>'
                             f'<div class="m"><span class="{"ok" if good else "no"}">{"Right" if good else "Wrong"}</span>'
                             f' · label: <b>{html.escape(gold)}</b>{" · " + html.escape(", ".join(bits)) if bits else ""}</div>'
                             f'<code>{html.escape((preds[i].get("raw_output") or "")[:140])}</code>'
                             f'<div class="id">{num} · {html.escape(i)}</div></div></div>')
            more = f"{counts[key]:,} in test · {len(picks[key])} shown" if counts[key] > len(picks[key]) else f"{counts[key]:,} in test"
            secs.append(f'<section id="{key}"><h3>{html.escape(short)}<small>{more}</small></h3>'
                        f'<p>{html.escape(desc)}</p><div class="grid">{"".join(cards)}</div></section>')
    headline = (f"Depth lifts correct answers from {100 * cmp_s['overall_correct']:.0f}% to {100 * s['overall_correct']:.0f}%"
                if cmp_s else f"{100 * s['overall_correct']:.0f}% of test instructions answered correctly")
    (out / "artifact.html").write_text(ART.format(headline=html.escape(headline), lede=html.escape(lede), figs=figs, cmp=cmp, n=f"{n:,}",
                                                  rows="".join(rows_html), nav="".join(nav), sections="".join(secs)))
    (out / "numbers.tsv").write_text("number\tid\tcategory\n" + "".join(f"{k}\t{i}\t{c}\n" for k, i, c in numbering))
    print(f"artifact page -> {out}/artifact.html ({len(numbering)} numbered examples, list in numbers.tsv)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--model", default="sft_a4_measure")
    ap.add_argument("--compare", default="sft_a3")
    ap.add_argument("--split", default="test")
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--title", default="Phase 3 test results: image + XYZ model (A4 + measuring questions)")
    ap.add_argument("--no-draw", action="store_true", help="reuse the images already in img/")
    args = ap.parse_args()
    run = Path(args.run)
    cfg = load_data_config(args.config)
    ev = run / "eval" / args.model

    def load(path, key="id"):
        return {r[key]: r for r in (json.loads(line) for line in open(path))}

    rows = load(ev / f"judged_{args.split}.jsonl")
    preds = load(ev / f"predictions_{args.split}.jsonl", "instruction_id")
    cmp_rows = load(run / "eval" / args.compare / f"judged_{args.split}.jsonl") if args.compare else None
    cmp_preds = load(run / "eval" / args.compare / f"predictions_{args.split}.jsonl", "instruction_id") if args.compare else {}
    recs = {}
    with open(run / "instructions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in rows:
                recs[r["id"]] = r

    out = run / "inspect" / f"gallery_{args.model}_{args.split}"
    (out / "img").mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=16)
    rng = np.random.default_rng(args.seed)
    cats = categories(rows, recs, cmp_rows)
    picks, counts = {}, {}
    for key, _, _, f in cats:
        ids = sorted(i for i, r in rows.items() if f(r))
        counts[key] = len(ids)
        picks[key] = [ids[k] for k in rng.permutation(len(ids))[: args.n]]
    todo = sorted({i for v in picks.values() for i in v}, key=lambda i: recs[i]["view"])
    cache = {}
    for j, i in enumerate([] if args.no_draw else todo, 1):
        cp = cmp_preds.get(i, {}).get("pred") if i in picks.get("xyz_fixed", []) else None
        img = draw(run, cfg, recs[i], rows[i], preds[i]["pred"], cp, font, cache)
        img.save(out / "img" / f"{i}.jpg", quality=86)
        if j % 25 == 0:
            print(f"[{j}/{len(todo)}] drawn", flush=True)

    n_all = len(rows)
    overall = sum(r["outcome"] in ("correct_point", "correct_refusal") for r in rows.values())
    groups = {"good": "What it gets right", "fa": "Unsafe: should have refused (refusal recall)",
              "fr": "Too cautious: refused when it could point (refusal precision)", "wrong": "Right to refuse, wrong reason",
              "wp": "Wrong points, by why they are wrong", "xyz": "What depth adds"}
    nav, secs, last_group = [], [], None
    for key, title, desc, _ in cats:
        g = key.split("_")[0]
        cls = "g" if g in ("good", "xyz") else "b"
        nav.append(f'<a class="{cls}" href="#{key}">{html.escape(title.split(":")[0] if ":" in title else title)}'
                   f'{": " + html.escape(title.split(":", 1)[1].strip()) if ":" in title else ""}<span class="n">{counts[key]}</span></a>')
        if g != last_group:
            secs.append(f'<div class="group">{html.escape(groups.get(g, g))}</div>')
            last_group = g
        cards = "".join(card(f"img/{i}.jpg", recs[i], rows[i], preds[i].get("raw_output"),
                             rows[i]["outcome"] in ("correct_point", "correct_refusal")) for i in picks[key])
        share = f"{100 * counts[key] / n_all:.1f}% of all {n_all}"
        secs.append(f'<section id="{key}"><h2>{html.escape(title)}<span class="count">{counts[key]} examples · {share}'
                    f'{" · showing " + str(len(picks[key])) if counts[key] > len(picks[key]) else ""}</span></h2>'
                    f'<p class="desc">{html.escape(desc)}</p><div class="grid">{cards}</div></section>')
    subtitle = (f"{n_all} {args.split} instructions from held-out scenes; correct overall {100 * overall / n_all:.1f}%. "
                f"Random examples per category (seed {args.seed}). Click an image to enlarge.")
    cmp_legend = ('<span><b style="background:#ff9600"></b>image-only model\'s point (in "Where depth fixed it")</span>'
                  if args.compare else "")
    (out / "index.html").write_text(PAGE.format(title=html.escape(args.title), subtitle=html.escape(subtitle),
                                                nav="".join(nav), sections="".join(secs), cmp_legend=cmp_legend))
    print(f"{len(todo)} images -> {out}/index.html")
    write_artifact(out, cats, counts, picks, recs, rows, preds, run, args.model, args.compare)
    print({k: counts[k] for k, *_ in cats})


if __name__ == "__main__":
    main()

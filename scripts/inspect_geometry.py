"""Inspect the per-view geometry of rendered InteriorGS views (overlay viewer, first version).

    conda run -n msg-nav python scripts/inspect_geometry.py --run data/runs/pilot [--sheets 12]

Per view (``msg_data.interiorgs.view_geometry``): visible floor from the rendered depth,
obstacles from the scene's splat occupancy, free floor and clearance. Checks:

- "depth would say obstacle": cells where the rendered depth puts an obstacle (5 cm to robot
  height) but the splat occupancy is free, more than 4 cm from any occupied cell (the depth
  noise that splat occupancy avoids).
- "free, map occupied": free cells that InteriorGS's occupancy map (0.1-1.0 m) marks occupied
  more than one map cell (5 cm) deep. The map sits about (0.5, 0.875) pixels off the splats
  under ``Scene.pixel_to_world``; that offset is applied here.

Writes ``<run>/inspect/summary.json`` and sheets: image with pixel classes | top-down | clearance.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion

from msg_data import geometry as G
from msg_data.data_config import load_data_config
from msg_data.dataset import read_png
from msg_data.interiorgs.scene import Scene
from msg_data.interiorgs.view_geometry import scene_occupancy, view_geometry

CLASS_RGB = {G.FLOOR: (40, 200, 40), G.OBSTACLE: (230, 40, 40), G.ABOVE: (60, 90, 230), G.BELOW: (230, 200, 0)}
BANDS = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 10)]
MAP_OFFSET_RC = (0.5, 0.875)


def map_in_robot_frame(scene: Scene, T_world_robot, grid: G.Grid) -> np.ndarray:
    """InteriorGS occupancy value per robot-grid cell (255 free, 0 occupied, 127 unknown, 1 outside)."""
    ctr = grid.centres()
    w = G.transform(np.concatenate([ctr, np.zeros(ctr.shape[:2] + (1,))], -1), T_world_robot)
    rc = np.round(scene.world_to_pixel(w[..., :2]) - np.array(MAP_OFFSET_RC)).astype(int)
    occ = scene.occupancy
    ok = (rc[..., 0] >= 0) & (rc[..., 0] < occ.shape[0]) & (rc[..., 1] >= 0) & (rc[..., 1] < occ.shape[1])
    out = np.ones(grid.shape, np.uint8)
    out[ok] = occ[rc[ok][:, 0], rc[ok][:, 1]]
    return out


def analyse(view_dir: Path, cfg, occ_cache: dict):
    sid = view_dir.name.rsplit("_v", 1)[0]
    if sid not in occ_cache:
        occ_cache.clear()
        occ_cache[sid] = scene_occupancy(sid, cfg)
    vg = view_geometry(view_dir, cfg, occ_cache[sid], cache_dir=view_dir.parent.parent / "cache" / "geometry")
    grid, px = vg["grid"], vg["pixels"]
    depth_obs = G.obstacle_counts(px["points_robot"], px["classes"], grid) > 0
    k2 = int(round(0.04 / grid.res))
    depth_false = depth_obs & ~binary_dilation(vg["obstacle"], iterations=k2)
    mp = map_in_robot_frame(Scene(vg["meta"]["scene"]), px["T_world_robot"], grid)
    k5 = int(round(0.05 / grid.res))
    free_map_occ = vg["free"] & binary_erosion(mp == 0, iterations=k5)
    x = grid.centres()[..., 0]
    a = grid.res ** 2
    s = {"view": view_dir.name, "camera": vg["meta"]["sensor"], "visible_m2": float(vg["visible"].sum() * a),
         "free_m2": float(vg["free"].sum() * a), "overhang_m2": float((vg["visible"] & vg["obstacle"]).sum() * a), "bands": {}}
    for lo, hi in BANDS:
        b = (x >= lo) & (x < hi)
        s["bands"][f"{lo}-{hi}"] = {"free": int((vg["free"] & b).sum()), "free_map_occupied": int((free_map_occ & b).sum()),
                                    "depth_obstacle": int((depth_obs & b).sum()), "depth_false": int((depth_false & b).sum())}
    return s, vg, free_map_occ, depth_false


def panel(rgb, vg, free_map_occ, depth_false, title, font):
    cls = vg["pixels"]["classes"]
    over = rgb.astype(np.float32).copy()
    for c, col in CLASS_RGB.items():
        m = cls == c
        over[m] = 0.55 * over[m] + 0.45 * np.array(col)
    grid = vg["grid"]
    # Top-down, forward up, camera foot point at the bottom centre: obstacles (splat occupancy)
    # dark red; free visible floor green; floor seen under an overhang orange; cells where depth
    # alone would have put an obstacle yellow; free cells the dataset map calls occupied magenta.
    td = np.full(grid.shape + (3,), 235, np.uint8)
    td[vg["obstacle"]] = (130, 0, 0)
    td[vg["free"]] = (60, 190, 60)
    td[vg["visible"] & vg["obstacle"]] = (255, 140, 0)
    td[depth_false] = (255, 230, 0)
    td[free_map_occ] = (220, 0, 220)
    H = rgb.shape[0]
    td_img = Image.fromarray(td[::-1]).resize((int(grid.shape[1] * H / grid.shape[0]), H), Image.NEAREST)
    import matplotlib
    cl = np.clip(np.where(vg["free"], vg["clearance"], 0) / 1.0, 0, 1)[::-1]
    cl_rgb = (matplotlib.colormaps["viridis"](cl)[..., :3] * 255).astype(np.uint8)
    cl_rgb[~vg["free"][::-1]] = 0
    cl_img = Image.fromarray(cl_rgb).resize(td_img.size, Image.NEAREST)
    canvas = Image.new("RGB", (rgb.shape[1] + 2 * td_img.width + 16, H + 22), "white")
    canvas.paste(Image.fromarray(over.astype(np.uint8)), (0, 22))
    canvas.paste(td_img, (rgb.shape[1] + 8, 22))
    canvas.paste(cl_img, (rgb.shape[1] + td_img.width + 16, 22))
    ImageDraw.Draw(canvas).text((4, 3), title, fill="black", font=font)
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="configs/data_v0.toml")
    ap.add_argument("--sheets", type=int, default=12, help="number of views to draw")
    args = ap.parse_args()
    cfg = load_data_config(args.config)
    run = Path(args.run)
    out_dir = run / "inspect"
    out_dir.mkdir(exist_ok=True)
    font = ImageFont.load_default(size=14)
    views = sorted(p for p in (run / "views").iterdir() if p.is_dir())
    draw = set(np.random.default_rng(0).choice(len(views), min(args.sheets, len(views)), replace=False).tolist())
    stats, panels, occ_cache = [], [], {}
    for i, v in enumerate(views):
        s, vg, free_map_occ, depth_false = analyse(v, cfg, occ_cache)
        stats.append(s)
        if i in draw:
            c = s["camera"]
            title = (f"{v.name}  cam {c['height_m']:.2f} m, {-c['pitch_deg']:.0f} deg down, hfov {c['hfov_deg']:.0f} | top-down: "
                     "green free floor, dark red obstacle (3D), orange floor under overhang, yellow depth-only obstacle, "
                     "magenta free but map occupied | clearance 0-1 m")
            panels.append(panel(read_png(v / "rgb.png"), vg, free_map_occ, depth_false, title, font))
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=1))
    for j in range(0, len(panels), 4):
        group = panels[j:j + 4]
        sheet = Image.new("RGB", (max(p.width for p in group), sum(p.height + 6 for p in group)), "white")
        y = 0
        for p in group:
            sheet.paste(p, (0, y))
            y += p.height + 6
        sheet.save(out_dir / f"sheet_{j // 4 + 1}.png")
    print(f"{len(views)} views")
    print("distance | free cells, of which map occupied (%) | depth obstacle cells, of which 3D free (%)")
    for lo, hi in BANDS:
        k = f"{lo}-{hi}"
        f = sum(s["bands"][k]["free"] for s in stats)
        fm = sum(s["bands"][k]["free_map_occupied"] for s in stats)
        d = sum(s["bands"][k]["depth_obstacle"] for s in stats)
        df = sum(s["bands"][k]["depth_false"] for s in stats)
        print(f"{k:>5} m  | {f:8d}  {100 * fm / max(f, 1):5.2f}%                 | {d:8d}  {100 * df / max(d, 1):5.1f}%")
    for key in ("visible_m2", "free_m2", "overhang_m2"):
        v = np.array([s[key] for s in stats])
        print(f"{key}: median {np.median(v):.2f}, p10 {np.percentile(v, 10):.2f}, p90 {np.percentile(v, 90):.2f}")


if __name__ == "__main__":
    main()

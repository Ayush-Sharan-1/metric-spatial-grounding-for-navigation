"""Compare splat occupancy (``msg_data.interiorgs.occupancy``) with InteriorGS's occupancy map.

    conda run -n msg-nav python scripts/validate_occupancy.py --scenes 0004_840011,0006_840125 [--grid]

Both use the map's band (0.1-1.0 m) for this comparison, on the map's 5 cm cells (our 2 cm
cells are max-pooled into each map cell), inside room outlines, with one map cell of tolerance.
The map sits about (0.5, 0.75-1.0) pixels off the splats under ``Scene.pixel_to_world``
(``--offset-rc 0.5,0.875`` compensates):

- extra: our occupied cells where the map is free, more than one map cell from any map
  obstacle, as a share of the map's free cells;
- missed: the map's occupied cells next to free space (obstacle edges, which matter for
  clearance) with none of ours within one map cell.
"""

import argparse
import itertools

import numpy as np
from scipy.ndimage import binary_dilation, maximum_filter

from msg_data.interiorgs.occupancy import scene_grid, splat_coverage
from msg_data.interiorgs.scene import Scene
from msg_data.interiorgs.splat import decode


def compare(scene: Scene, occupied: np.ndarray, grid, offset_rc=(0.0, 0.0)) -> dict:
    occ, inside = scene.occupancy, scene.inside_rooms
    rr, cc = np.mgrid[0:occ.shape[0], 0:occ.shape[1]].astype(float)
    xy = scene.pixel_to_world(np.stack([rr + offset_rc[0], cc + offset_rc[1]], -1))
    k = int(np.ceil(0.05 / grid.res))
    ours = grid.sample(maximum_filter(occupied, size=k), xy, outside=False) & inside
    m_occ, m_free = (occ == 0) & inside, (occ == 255) & inside
    extra = ours & m_free & ~binary_dilation(m_occ)
    edge = m_occ & binary_dilation(m_free, iterations=2)
    missed = edge & ~binary_dilation(ours)
    return {"extra_pct": 100 * extra.sum() / max(m_free.sum(), 1), "missed_edge_pct": 100 * missed.sum() / max(edge.sum(), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--res", type=float, default=0.02)
    ap.add_argument("--grid", action="store_true", help="sweep k_sigma, min_opacity, min_count")
    ap.add_argument("--offset-rc", default="0,0", help="map pixel offset (rows,cols) added before mapping to world")
    ap.add_argument("--loose-lower", action="store_true", help="count Gaussians whose spread (not centre) reaches the band")
    args = ap.parse_args()
    combos = list(itertools.product([1.5, 2.0, 2.5], [0.3, 0.5], [1, 2, 3])) if args.grid else [(2.0, 0.5, 1)]
    results = {c: [] for c in combos}
    for sid in args.scenes.split(","):
        scene = Scene(sid)
        g = decode(scene.ply)
        grid = scene_grid(scene, args.res)
        cache = {}
        for k, op, n in combos:
            if (k, op) not in cache:
                cache[(k, op)] = splat_coverage(g, grid, 0.10, 1.0, k_sigma=k, min_opacity=op, strict_lower=not args.loose_lower)
            results[(k, op, n)].append(compare(scene, cache[(k, op)] >= n, grid, tuple(float(v) for v in args.offset_rc.split(","))))
    print("k_sigma  min_opacity  min_count | extra (% of map-free)  missed edges (%)   [mean over scenes; worst]")
    for c in combos:
        e = np.array([r["extra_pct"] for r in results[c]])
        m = np.array([r["missed_edge_pct"] for r in results[c]])
        print(f"  {c[0]:4.1f}      {c[1]:.1f}         {c[2]}     |  {e.mean():5.2f}  [{e.max():5.2f}]          {m.mean():5.1f}  [{m.max():5.1f}]")


if __name__ == "__main__":
    main()

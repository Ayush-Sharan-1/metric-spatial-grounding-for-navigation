# Decisions

Choices the design document leaves open, made with the user, and findings while
implementing. Newest phase last. The design document itself is only edited with the user's
approval.

## Phase 0: repo and infrastructure (2026-11-28)

### Choices (user)

- **Environment:** one conda env, `msg-nav` (Python 3.11), a clone of the tabletop env
  `metric-spatial-grounding` with the old repo's editable install removed. (A second,
  Habitat-Sim env existed briefly and was removed with the switch to InteriorGS.)
- **Package names:** `msg_model` and `msg_data` kept.
- **Seeding:** `msg_model` adapted to the navigation format now (not copied with the tabletop
  data code). Verbatim: `xyz_processor.py`, `geo_branch.py`, `build.py`, `loss.py`, `config.py`,
  `tests/test_xyz_branch.py`, `configs/train_v0.toml`. Adapted: `formatting.py`, `collate.py`,
  `infer.py`, `train.py`, and the collator and GPU tests.
- **Depth on disk:** uint16 PNG in 1 mm steps (up to 65.5 m). The tabletop 0.1 mm steps stop
  at 6.55 m.
- **Answers:** waypoint point label `waypoint`; refusals exactly "No valid waypoint." and
  "Target not visible."; auxiliary QA distances in metres with 2 decimals ("0.85 m").
- **Test data:** a tiny rendered sample (`scripts/make_fixture.py`), git-ignored.

### Data source: InteriorGS (user, 2026-11-28)

- **Chosen:** InteriorGS (`spatialverse/InteriorGS`): 1,000 indoor scenes (homes, offices,
  shops, restaurants, ...), hand-designed and path-traced, then reconstructed as 3D Gaussian
  splats; with floor plans (rooms, walls, doors/windows), occupancy maps and 3D object boxes
  (~554k instances). All indoor scene types are in scope. Stored at `~/datasets/interiorgs`.
- **Rejected:** Habitat-Sim with HSSD (looks like an old video game) and HM3D (scanned meshes
  with holes, melted thin objects, mirror artefacts): renders not usable. Hypersim (fixed
  camera views, sparse staged rooms) and ARKitScenes (handheld close-ups, little open floor,
  no per-pixel labels) were compared on sample sheets.
- **Terms:** non-commercial research only, no redistribution, cite in publications. Renders
  and scene files never go into git.

### Formats (implementation)

- **View folder:** `rgb.png`, `depth.png` (z-depth, 1 mm), optional `sem.png` (none for
  InteriorGS, which has no per-pixel labels), `meta.json` with `camera.K` (OpenCV, pixel
  centres at integers, principal point at ((W-1)/2, (H-1)/2)), `T_world_cam` (OpenCV camera to
  InteriorGS world: z up, metres, floor at z = 0), camera spot and heading, `sensor` (camera
  height, pitch, FOV) and `depth_source` ("splat median depth").
- **Instruction record:** `{id, view, split, kind: "waypoint" | "qa", text, anchor?: {px},
  answer}` where `answer` is `{type: "point", px}`, `{type: "refusal", reason:
  "no_valid_waypoint" | "not_visible"}` or `{type: "distance", value_m}`. A `<point>` in
  `text` is replaced by the anchor in Molmo point syntax (label `point`).
- **Output parsing** (`formatting.parse_answer`): a point anywhere wins; then an exact refusal
  sentence (case, spacing and the final full stop ignored); then the first "<number> m";
  otherwise `unparsed`. Prediction records keep the raw output.
- **Training validation is disabled** until the Phase 2 evaluator exists (`train` refuses to
  start with `val.every > 0`). How `best.pt` is chosen is still open.

### Findings: InteriorGS

- **Files:** per scene a SuperSplat-compressed PLY (0.5-1.4 M Gaussians, ~55 MB), `labels.json`
  (8-corner boxes; floor, wall and ceiling instances have no box), `occupancy.png/json` (5 cm
  grid of the 0.1-1.0 m height band), `structure.json` (rooms, walls as centre line + thickness
  + height, curved walls as polylines; holes = doors, windows, openings). Many scenes have no
  room types.
- **Compressed PLY:** the packed quaternion slots are (w, x, y, z); reading them as (x, y, z,
  w) renders spiky, smeared surfaces.
- **Occupancy map:** pixel (row, col) = ((y - lower.y) / scale, (upper.x - x) / scale), as in the
  dataset's `visualize_meta.py`. It marks empty ground outside the building as free, so camera
  spots must also lie inside a room outline.
- **Floor at z = 0:** rendered floor back-projects to z = 0 within +-1 cm (9 views, 5 scenes);
  fixture views: -2 to +10 mm.
- **Wall thickness is centred on the wall line:** Gaussians peak 0-1 cm from the centred face.
- **Camera heading matters** (19 random scenes, 8 spots each, camera 1.2 m high, pitch -20 deg,
  HFOV 60 deg): with a random heading the median view shows 10% floor and 42% of views show
  under 5% (facing a wall up close); facing the longest free line of sight, median 35%, 94% of
  views show at least 5% and 85% at least 20%.
- **Splat depth is approximate,** against exact floor-plan geometry (pixels within max(15 cm,
  5%) of the true surface; rugs, skirting boards and wall decor count as error):

  | Distance | Floor, median depth: typical / 1 in 10 worse than | Wall, median depth: typical |
  |---|---|---|
  | 1-3 m | 3 cm / 11 cm | 4-5 cm |
  | 3-6 m | 4 cm / 12-16 cm | 5-6 cm |
  | 6-8 m | 5 cm / 18 cm | 7 cm |
  | 8-12 m | 9 cm / 21 cm | 11 cm |

  Expected depth (sum w z / sum w) is 1.5-3x worse; `depth.png` therefore holds median depth.
  Both are blends of Gaussian-centre depths, so even an ideal surface of Gaussians of size s
  reads a few s off (unit test: -8 mm with 4 mm Gaussians). Exact floor and wall depth is
  available from the floor plan (`scene.structure_depth`).
- **Rendering:** plain PyTorch, about 1.5 s per 640x480 view on the laptop RTX 5070 Ti.
- **Download:** the Hub allows 1,000 API requests per 5 minutes; `snapshot_download`, when
  rate-limited, returns the partial folder as if complete. The download script paces requests
  and verifies file sizes.
- **Tokenizer:** Molmo2 splits numbers into single digits. Answer lengths with the end token:
  waypoint point 22 tokens, refusal 5, "0.64 m" 6.
- **Zero-shot preview** (GPU test, synthetic prompts): Molmo2-4B answers waypoint, clearance
  and distance prompts with prose instead of a point, refusal or number.

### Checks passed

- 32 CPU tests (`pytest -q`): splat decoding round trip, renderer (a Gaussian lands on its
  pixel; a floor of Gaussians renders the analytic floor depth), occupancy mapping, free space,
  camera spots, exact wall/floor depth, camera conventions; the XYZ processor alignment with
  Molmo2's image processor; the collator on real InteriorGS views for all three answer types.
- GPU tests on the laptop RTX 5070 Ti: answer-only loss equals Molmo2's loss for point,
  refusal and distance answers; with W_z = 0 the A4 logits equal the base model's exactly
  (max difference 0.0) and the greedy decodes match.

### Still open for Phase 0

- AWS: region of the G-family quota, AWS CLI and credentials, a short dummy training job,
  rendering on AWS.

### Flagged for later phases

- Which depth the XYZ arm sees: splat depth (noisy, like a sensor) or exact geometry where
  available.
- Labels from geometry: floor plane and walls are exact; objects are only boxes (a chair's box
  includes the empty space under its seat); the occupancy map is a 5 cm grid of the 0.1-1.0 m
  band.
- `geo.lambda_max_m = 4.0` (longest wavelength of the XYZ encoding) was tuned for tabletop
  depths up to about 1.5 m. Indoor depths reach about 10 m. The design's "Depth / point-map
  input" section is still empty.
- A faster renderer (gsplat) needs the CUDA toolkit (nvcc) to build for Blackwell; only if
  rendering speed becomes a bottleneck.

## Phase 1: data pipeline (started 2026-11-28)

### Choices (user)

- **Geometry source:** the floor plane is exact (InteriorGS, z = 0). Obstacles come from the
  scene's splats in 3D (`interiorgs/occupancy.py`), not from rendered depth (first choice,
  replaced after the pilot). What the camera sees comes from rendered depth.
- **Depth below the floor counts as floor** (`geometry.below_is_floor`): shiny-floor
  reflections. None of the 54 stair-like objects in InteriorGS reaches below the floor.
- **Obstacle band:** 5 cm to 1.0 m above the floor (robot height 1.0 m). Rugs are traversable
  and count as floor. 1.0 m matches InteriorGS's occupancy map, for cross-checking.
- **Camera:** varied per view, uniform: height 0.5-1.0 m (never above the robot top), tilt
  15-45 deg down, horizontal FOV 60-90 deg; 640x480.
- **Splits:** random by scene, 900 / 50 / 50 (`configs/interiorgs_splits.json`, seed 0, made
  by `scripts/make_splits.py`, which refuses to overwrite).

### Implementation defaults (not decided by the user; easy to change)

- Top-down grid 2 cm, 10 m ahead x 6 m to each side (`configs/data_v0.toml`).
- 8 views per scene; camera spots at least 0.5 m from occupied map cells and 1 m apart; each
  facing its longest free line of sight.
- A grid cell is visible floor if its centre projects onto a floor pixel whose depth is not
  nearer than the cell by more than 5 cm (occlusion test; noise can only hide cells).
- Splat occupancy: a Gaussian counts if centre +- 2 sigma (vertical) overlaps the band and its
  opacity is >= 0.5; it marks the cells in its 2-sigma footprint (+ half a cell); a cell is
  occupied when >= 3 Gaussians cover it. Footprints err 2-3 cm large at edges. Cached per
  scene in `data/cache/occupancy` (`scripts/build_occupancy.py`).

### Findings (pilot: 10 train scenes, 74 views, `scripts/inspect_geometry.py`)

- **Shiny floors:** the splats store reflections as geometry below the floor. On average 30%
  of open-floor pixels read below the floor (more than 20% in 33 of 74 views; 93-96% on a
  glass floor). The ray must have crossed the solid floor, so these pixels are floor.
- **False obstacles near low cameras:** open floor within 2 m reads as an obstacle (5 cm to
  1 m) in 11% of pixels for cameras at 0.5-0.67 m, 5% at 0.83-1.0 m. Of depth obstacle cells
  within 1 m, 67% lie where the occupancy map is free (27% at 1-2 m, 8-11% beyond 2 m).
- **Hidden overhangs:** floor seen under chair seats and tables, where the map is occupied:
  7-10% of visible floor cells at 1-10 m. Depth only gives the footprint of surfaces it sees.
- **Occupancy from the splats' 3D positions** (Gaussian centres in the band, opacity >= 0.5):
  marks only 0.2-0.7% of the map's free cells occupied, but misses 11-35% of its occupied
  edge cells (large flat surfaces have few, large Gaussians). Using Gaussian extents instead
  of centres should close that gap (not tested yet).
- Rendering: about 1.2 s per view including scene loading.
- **Splat occupancy vs InteriorGS's map** (10 random train scenes, map band 0.1-1.0 m, 5 cm
  cells, one cell of tolerance, `scripts/validate_occupancy.py`): with the settings above, ours
  marks 1.2% of the map's free cells occupied and misses 5.2% of its occupied edge cells (worst
  scene 16%: one-cell rims and 5-10 cm wider map footprints around some furniture). Looser or
  stricter settings trade one for the other (0.5%/6.6% to 10%/3%).
- **The occupancy map is offset** from the splats by about 0.5 pixel in rows and 0.75-1.0 in
  columns (2.5-5 cm) under the `visualize_meta.py` mapping (overlap 0.80-0.86 -> 0.85-0.91 when
  shifted). The splats match the floor-plan walls to 1 cm, so the map (or that mapping) is off.
  We use the map only for camera spots (0.5 m clearance) and cross-checks.
- **Pilot after the switch** (74 views): free floor cells that the map calls occupied: 0.4-1.7%
  (was 7-10% with depth obstacles). Depth alone would have added false obstacles in 47% of its
  obstacle cells within 1 m and 17% at 1-2 m. Visible floor per view: median 8.0 m2 (p10 2.6);
  floor seen under overhangs, correctly not free: median 0.9 m2.
- **Open:** depth noise still hides floor cells (floor pixels reading as obstacles fail the
  visibility test), leaving holes in the visible floor near low cameras.

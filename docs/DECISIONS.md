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
- **Camera:** varied per view, uniform: height 0.8-1.0 m (first 0.5-1.0 m; narrowed because low
  cameras leave more depth-noise holes in the visible floor, and to keep variation down for
  the initial baseline: views at 0.5 m look very different from 0.8-1.0 m), tilt 15-45 deg down, horizontal FOV 60-90 deg; 640x480. Close-range floor
  stays in view through the tilt: at 0.8 m the nearest visible floor is 0.1-1.0 m away.
- **Depth noise overruled by the 3D map** (`geometry.overrule_obstacle_noise`,
  `overrule_depth_noise`): a pixel depth reads as an obstacle counts as floor if its point and
  its ray down to the floor are free in the splat occupancy (4 cm margin). Points above 1 m are
  never overruled.
- **Distance range** for waypoint prompts: 0.5-4 m (2026-11-29).
- **First dataset:** prompt types A (robot-relative), D (clearance modifiers) and G (refusals);
  B, C and F next. Wording from templates with a few phrasings; paraphrases later. 16 views
  per scene (about 14.4k train views, 800 val, 800 test).
- **Prompt rules (A + D + G):** angles are polar (distance from the robot, direction off
  straight ahead); "as far ahead as possible" later; "Target not visible." when the named
  spot is free floor the camera cannot see (occluded or outside the image), otherwise "No
  valid waypoint." when no valid point lies within the tolerance; numbers in steps of 0.1 m
  (ahead), 10 cm (sideways), 5 deg (angles, 5-45 deg), 5 cm (clearances, from 10 cm).
  Position tolerance (labels, refusals): 10% of the named distance, at least 10 cm; evaluation
  reports success at several tolerances plus distance error and clearance shortfall.
- **First-dataset mix:** refusals 10% = 7% "No valid waypoint." + 3% "Target not visible.";
  about half the waypoint prompts carry a clearance modifier; A1/A2/A3 equal thirds; 8 prompts
  per view (about 115k train examples).
- **Splits:** random by scene, 900 / 50 / 50 (`configs/interiorgs_splits.json`, seed 0, made
  by `scripts/make_splits.py`, which refuses to overwrite).

### Implementation defaults (not decided by the user; easy to change)

- Top-down grid 2 cm, 10 m ahead x 6 m to each side (`configs/data_v0.toml`).
- Camera spots at least 0.5 m from occupied map cells and 1 m apart; each
  facing its longest free line of sight.
- A grid cell is visible floor if its centre projects onto a floor pixel whose depth is not
  nearer than the cell by more than 5 cm (occlusion test; noise can only hide cells).
- Splat occupancy: a Gaussian counts if centre +- 2 sigma (vertical) overlaps the band, its
  centre is at least at the band bottom (5 cm; carpets up to about 4 cm stay floor), and its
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
- **Overrule effect** (pilot, 74 views): free floor per view median 6.7 -> 7.0 m2; within 1 m
  of the robot +8%; free cells the map calls occupied unchanged (0.4-1.5%).
- **Camera height study** (12 train scenes, 36 spots, heights 0.5-1.0 m at 30 deg down, 70 deg
  FOV; `data/previews/height_study/`): open floor within 1 m read as an obstacle by depth:
  18% at 0.5 m, 10% at 1.0 m. Image quality: no clear difference by height to the user's eye
  (my reading of smeared near floor at 0.5 m was not confirmed).
  Pilot free floor per view: about 6 m2 below 0.83 m, 8 m2 above. The pilot run
  (`data/runs/pilot`) used the old 0.5-1.0 m range.
- **Where valid waypoints exist** (pilot_v2: 20 train scenes, 154 views, camera 0.8-1.0 m):
  share of views with at least one spot of the given clearance whose whole clearance circle is
  visible floor, by distance from the robot. 10 cm: 0-0.5 m 22%, 0.5-1 m 93%, 1-3 m 94-99%,
  3-4 m 84%, 4-5 m 70%, 5-6 m 45%. 30 cm: 42-60% at 0.5-3 m, 41% at 3-4 m. Nearest visible
  floor: median 0.57 m from the robot.
- **Visibility check, revised:** floor pixels can fail the depth-based occlusion test only
  because a small height error is a large depth error at a shallow angle, and far away one
  pixel spans more floor than the 5 cm tolerance. The 3D-map overrule now covers floor pixels as
  well as obstacle pixels (point and ray down to the floor free in the splat occupancy). Pilot_v2
  (154 views): free floor per view median 8.2 m2; label moves off the named spot 37% -> 24%.
  For real data later (no 3D map), the occlusion tolerance would need to scale with the pixel's
  floor footprint.
- **Carpets:** with the first occupancy rule (vertical spread overlapping the band), the top of a
  3.8 cm carpet became an obstacle and hid the floor behind it. Requiring the Gaussian centre at
  or above 5 cm: extra occupied 1.17% -> 0.83% of map-free cells, missed edges 5.2% -> 5.4%
  (10 train scenes vs InteriorGS's map).

### Labels (A + D + G), implementation (`src/msg_data/labels.py`, `scripts/make_labels.py`)

- Outcome rules: named spot outside the grid or image -> not visible; occupied and the camera
  sees the spot or what covers it -> blocked; occupied otherwise -> not visible (see "Deep
  obstacles" below for what "covers it" means); free but not visible -> not visible; else the spot
  if valid, else the nearest valid cell centre within the tolerance, else no valid waypoint. A
  cell's capacity = min(clearance, distance to the nearest non-visible cell): a waypoint with
  clearance C needs capacity >= C (its whole clearance circle is visible floor, free of obstacles).
- Mix per view: each slot draws its answer type (refusal shares), prompt type (A1/A2/A3) and
  clearance flag first, then searches prompts with that outcome, so the configured mix holds.
- Defaults (not decided by the user): sideways offsets 10-150 cm; clearances 10-50 cm; the
  0.5-4 m range applies to the named spot's distance from the robot; half of the "no valid"
  examples are near-misses (same spot, clearance one 5 cm step above the best available, paired
  with the same spot one step lower, a positive); three phrasings per prompt form and for the
  clearance sentence.
- Pilot_v2 (154 views, 1,209 instructions): 91% points, 6.0% no valid waypoint, 2.7% not
  visible; A1/A2/A3 398/411/400; 52% with clearance; 37 near-miss pairs; label moved off the
  named spot in 24% of points (median 10 cm). Point prompts by named distance: 0-1 m 131,
  1-2 m 391, 2-3 m 317, 3-4 m 255. Refusal shares fall slightly short of 7% / 3% where a view
  cannot supply one (the slot falls back to a point).
- **Robot zone (user, 2026-11-29):** the floor between the robot and the image's bottom edge
  (cells in front of the camera that project below the bottom edge, within the image width) is
  the robot's own zone: a clearance circle may extend over it (`labels.bottom_edge_free`). The
  image's sides and top still count as unseen. The image border already acted like an obstacle
  for the circle (the label moves inside the view if a point within the tolerance fits).
  Pilot_v2 "no valid waypoint" causes after the change (67): obstacles 64%, circle partly hidden
  19%, circle off the sides or top 16% (before: 55% / 16% / 29%).
- **Unseen share of the clearance circle (user, 2026-11-29):** up to 5% of the circle's area may
  be unseen (sides or top of the image, or hidden; the robot's zone counts as seen). If no point
  within the tolerance meets that, but one is clear of obstacles, the answer is "Target not
  visible."; otherwise "No valid waypoint." (`labels.max_unseen_frac`). Pilot_v2: 3 such "not
  visible" answers; the other former edge refusals became points.
- **Refusal shares** (implementation): many views (open rooms) cannot supply a refusal, which left
  "no valid" at 4.8% instead of 7%. More tries per slot barely helped (5.3%, three times slower),
  so `make_labels.py` carries the shortfall over: views that can supply refusals are asked for
  more until the running shares reach the targets. Pilot_v2: 90.0% points, 7.0% no valid
  waypoint, 3.0% not visible; 38 near-miss pairs. Side effect: refusals concentrate somewhat in
  cluttered views, and the result depends on the order of views (sorted by name).
- **Labelling speed** (implementation): a view's geometry takes about 1 s, almost all of it the
  depth-noise overrule (`geometry.overrule_obstacle_noise`); writing its prompts takes 0.08 s.
  `make_labels.py` now runs in parallel (`--workers`, default 8) over fixed groups of 10 scenes,
  with the refusal carry-over within each group, so the output does not depend on the number of
  workers (checked on 20 scenes: sequential, parallel and cached outputs are byte-identical; overall
  7.0% / 3.0%). The overrule mask is saved per view in `<run>/cache/geometry` (about
  5 KB per view) with the geometry and occupancy settings and a checksum of the depth, and is
  recomputed when either changes. Relabelling with new prompt settings: 280 views in 22 s.
- **First dataset `runs/v0`** (on E:, `configs/data_v0.toml`): 1,000 scenes, 14,399 views (train
  12,985 / val 744 / test 670; 653 scenes have all 16 views, 2 have none: 0131_840021,
  0976_841915), 5.5 GB, 5 h 20 min to render. Labels: 112,502 instructions; 90.0% point, 7.0% no
  valid waypoint, 3.0% not visible (same in each split to 0.2 points; per 10-scene group "no
  valid" 6.2-7.4%); A1/A2/A3 37.2k/37.8k/37.5k; 53% with clearance; 3,843 near-miss pairs; 26% of
  points moved (median 9 cm). 252 views (64 scenes) give no prompt, mostly no free floor within
  0.5-4 m; 124 give fewer than 8. Time on E: first labelling 57 min, relabel from the cache
  8 min (reading the views from E dominates); output identical on rerun.
- **Views with no obstacle in the grid** (2 views, scene 0053's roof terrace, walls made of a few
  large Gaussians that the 0.5 m footprint limit drops): clearance is unbounded; recorded as
  `max_clearance_m: null`, and no near-miss pair is made there (this crashed the first run).
- **Deep obstacles** (user decision, option 2 of two): with only "surface seen at the spot's
  pixel within 30 cm of the spot", spots inside a deep obstacle the camera sees (a sofa, a bed,
  a cabinet, a wall) were labelled "not visible", because the camera sees the obstacle's front,
  more than 30 cm before the spot (866 instructions, 0.8%). Now the surface also counts if the
  floor from below it to the spot is occupied all the way (first 4 cm excepted): one continuous
  obstacle. Open floor between means something else hides the spot (not visible).
  Weak spot, flagged as the user asked: the trace can run through a wall, or furniture standing
  against one, to a spot really behind it. Such instructions get `wall_flag` (`Scene.wall_flag`,
  from the floor plan in `structure.json`): "trace crosses a wall" (crosses a wall's centre line
  and the spot is not inside the wall's thickness + 5 cm), "trace ends in another room", "spot
  outside the rooms". v0 after the change: 3,567 instructions decided by the trace (2,037 no
  valid waypoint, 1,525 points), 638 of them flagged (605 / 2 / 31); answer mix still 90.0 / 7.0
  / 3.0%. On sheets the flags were real (spots behind walls, cabinets against walls, outside
  windows, beyond a roof edge); unflagged ones were spots inside the obstacle, though one had a
  2.3 m trace through a large block that is not a floor-plan wall.
  User decisions (2026-11-29): flagged instructions are kept, labelled by the rule, with the
  flag recorded for later analysis; a spot inside an obstacle still moves to free floor within
  the tolerance when there is some (the design's tolerance rule applies to every spot).
- **Obstacles the map misses** (checked on all v0 views: solid depth surface at least 20 cm up,
  within 5 m, no map obstacle within 20 cm): 1.5% of views have 0.25 m2 or more, 0.1% 1 m2 or
  more. The worst cases are mostly glossy floors whose depth reads 20 cm or more above the floor
  (the map is right there) and glass looking outside; real misses are coarse exterior walls
  (scene 0053).

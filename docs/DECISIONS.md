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

### Cloud machines: AWS and Vast.ai (2026-11-29)

- **Two providers, one job** (user): Vast.ai does what AWS does, for when AWS has no capacity
  or for parallel runs. `scripts/cloud/job.sh` is the job on any machine (env, code + data from
  S3, zero-shot or training, results to S3 every 5 minutes, then the machine removes itself; a
  watchdog after `MAX_HOURS`); `scripts/aws/launch.sh` and `scripts/vast/launch.sh` only rent the
  machine (`zero-shot MODEL` or `train NAME ARM [overrides]`; shared part `scripts/cloud/common.sh`).
  Both read and write the same S3 folders, so a run stopped on one provider resumes on the other
  (`train.py --resume` from `train/NAME/last.pt`). Each launch uploads its own code bundle, and,
  only when they changed, the run's small files (`runs/v0/meta.tar.gz`: config, instructions,
  measuring questions, scenes, geometry cache) and the occupancy cache (`data/occupancy.tar.gz`,
  needed by validation during training). Packed because `aws s3 sync` of the ~15,000 small
  files from E: took half an hour; packing takes about a minute.
- **Which provider** (user, 2026-11-29): AWS first, paid from the course's credits; on-demand
  (`SPOT=0`) is fine there. When AWS has no free capacity, extra jobs go to Vast at once rather
  than waiting (e.g. AWS fits 4 parallel jobs, 5 are needed: the 5th goes to Vast). Time matters
  more than cost for now (deadline). With the current quotas AWS fits 4 single-GPU jobs (2
  on-demand + 2 spot, g6.xlarge or g6e.xlarge); increases to 32 vCPUs each are pending.
- **AWS:** region us-east-2, bucket `msg-nav-<account>-use2`, instance role `msg-nav-ec2`. The
  on-demand and spot G quotas are 8 vCPUs each (on-demand approved 2026-11-29; e.g. two
  g6.xlarge / g6e.xlarge or one g6e.2xlarge; P instances need their own request). Spot prices here: g6.xlarge
  (L4 24 GB) about $0.42/h, g6e.xlarge (L40S 48 GB) about $1.67/h; default g6.xlarge.
- **Vast.ai** (user choices): on-demand, any verified host (not only datacenters, accepted for
  the InteriorGS terms), S3 through IAM user `msg-nav-vast` (list the bucket; read `code/`,
  `runs/v0/`, `data/`, `train/`; write `runs/v0/eval/`, `train/`, `logs/`; no delete), kept in
  the laptop's AWS CLI profile `msg-nav-vast` and passed to each machine as environment
  variables. CLI: `vastai` 1.12 in `~/.local/bin` (Vast's installer; not pip, which would pin
  pillow 12 in `msg-nav`). Image `vastai/base-image:cuda-12.8.1-auto`; offers filtered to one
  GPU, at least 24 GB, Ampere or newer (bf16), CUDA 12.8 drivers, reliability 0.98, cheapest
  first. Prices seen: RTX 3090 about $0.22/h, RTX 4090 $0.40, L40S $0.60, A100 $0.84. A machine
  destroys itself with the instance key Vast puts in the container (`CONTAINER_API_KEY`).
- **Setup hangs** (found by the other session: a US Vast host sat 18 minutes in the Miniforge
  download, which had no timeout; the log only reached S3 once training started): downloads from
  outside AWS now time out (15 min) and retry; any failed setup step removes the machine at once;
  a machine not training after `SETUP_MAX_MIN` (60) minutes removes itself; the log goes to S3
  at "tools ready", "data ready" and "env ready". Vast hosts in China are skipped by default
  (`ALLOW_CN=1` to allow), since GitHub, pip and Hugging Face are often slow or blocked there.
- **Egress** (user asked for a check): each Vast launch pulls about 5.9 GB from S3 (views,
  run files, occupancy cache; + 0.7 GB `last.pt` on a resume), billed as internet egress after
  the account's free 100 GB a month ($0.09/GB). At Phase 3's scale (tens of GB a month) that is
  free, so no Cloudflare R2 copy for now (revisit above about 15 Vast launches a month or with a
  much larger dataset). `scripts/cloud/egress.py report` (run by every Vast launch, which also
  records itself in `egress/YYYY-MM/` in the bucket) shows the month's total: Cost Explorer (all
  egress, up to a day behind) + this ledger's last two days; it warns above 80% and past 100 GB.
- **Vast dummy training job passed** (A3, 64 instructions, 10 steps at micro-batch 1, validation
  on 8; RTX 3090, $0.20/h): launch 2 min; machine start to training about 8 min (6 min data,
  conda env, 2.5 min Molmo2-4B download); 0.76 s/step, peak 10.5 GB; validation through the
  evaluator; `last.pt` (687 MB), `best.pt` (229 MB), `done.json`, metrics in `train/dummy_vast/`;
  the machine destroyed itself. About 12 minutes, $0.04. First try failed: Vast's image sets its
  own conda envs folder, so the env is now created by path (`conda create -p`) and the job stops
  early if the env has no working torch + GPU.
- **AWS dummy training job passed, resuming the Vast one** (`dummy_vast` continued from step 10
  to 20 on a g6.xlarge spot, L4, about $0.42/h; first launch with the setup-hang hardening):
  launch 16 s (inputs unchanged in S3); machine start to training about 6 min (40 s data, 2.5 min
  conda env, 2.5 min Molmo2-4B download from Hugging Face); `[resume] from step 10`; 0.90 s/step,
  peak 10.5 GB; validation at step 20; new `last.pt` and `done.json` (20 steps) in S3; the
  machine terminated itself. About 10 minutes in all. So a run can move between providers.
- **Zero-shot baselines ran on AWS** (Molmo2-4B and Molmo2-ER, one g6.xlarge spot each, in
  parallel): all of val (5,786) and test (4,932), `bare` and `format`, batch 8, about 5 h per
  model; predictions in `runs/v0/eval/zs_*/` in S3; both machines terminated themselves.
- **Eval and sam3 jobs** (2026-11-30, for the other session's Phase 3 scoring and Phase 4
  obstacle names). `eval NAME ARM [--split test] [--ckpt best|last] [--limit N]`: pulls only
  `train/NAME/<ckpt>.pt`, runs `scripts/predict.py` (the model rebuilt from the configuration and
  arm saved in the checkpoint, so it matches training; waypoint instructions only), writes
  `train/NAME/eval/predictions_<split>.jsonl`, resumable. AWS test (16 val instructions,
  on-demand g6.xlarge): setup 3 min, about 10 min in all. `sam3 SHARD NSHARDS`:
  `scripts/sam3_detect.py --shard` in its own conda env (`requirements-sam3.txt`: SAM 3 needs
  transformers 5.x, Molmo2 4.57.1); facebook/sam3 is gated, so a private copy of the laptop's
  Hugging Face cache folder is in the bucket (`data/sam3_model.tar`, 3.4 GB; the SAM licence
  allows copies) and the machine runs offline; the scenes' `labels.json` go as
  `data/interiorgs_labels.tar.gz`; output `runs/v0/sam3/`. AWS only (the Vast key cannot write
  there). The run's `reasoning*.jsonl` files are now part of `runs/v0/meta.tar.gz`.

### Still open for Phase 0

- Rendering on AWS.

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

## Phase 2: evaluator and baselines (started 2026-11-29)

- **Evaluator** (`src/msg_data/evaluate.py`, `scripts/evaluate.py`): a predicted pixel is judged
  where its camera ray meets the floor, against the label geometry (same visible floor, obstacle
  map and clearance). Success at tolerance T = the floor cell is valid for the asked clearance
  and within T of the named spot; reported at 5/10/20 cm, 5/10/20% and the training tolerance.
  Outcomes per instruction: correct/wrong point, false refusal, false acceptance, correct
  refusal, plus "unparsed" (prose, a bare distance): a failure on feasible cases, "not refused"
  for refusal recall, not a false acceptance. Breakdowns by prompt type, distance, clearance,
  near-miss negatives, wall-flagged, and the clearance gap of "no valid" cases.
- **Floor-point rounding** (found by the oracle check): named spots are multiples of 10 cm, i.e.
  exactly on 2 cm cell corners, and float error from pixel -> floor picked a neighbouring cell
  for 13 of 5,207 val labels. Floor points are rounded to 1 micrometre.
- **Oracle check** (labels as predictions, `--oracle`), val: 100% at the training tolerance,
  refusal precision/recall 100%. Stricter tolerances cap even the labels: 86.4% at 10 cm,
  95.3% at 20 cm, 99.0% at 10%, because the nearest valid spot can be further than that. The
  results table shows this row as the ceiling (`scripts/results_table.py`).
- **Zero-shot runner** (`scripts/run_zero_shot.py`, resumable): variants `bare` and `format`;
  the format note (my wording, not tuned): "If such a spot exists, point to it. If no spot
  meets the request, answer exactly "No valid waypoint." If the spot is hidden or outside the
  image, answer exactly "Target not visible."". Greedy, 48 new tokens, batch 4, about 0.7 s
  per instruction on the laptop GPU. Pilot (Molmo2-4B, 48 val instructions): bare: 42% prose
  or a distance instead of a point, 2% correct; format: refuses 90% of feasible cases.

- **Zero-shot results (2026-11-29/30)**, AWS g6.xlarge spot (L4), two machines for about 5.5 h.
  Correct overall (a refusal counts when one is due, whatever its reason) / correct points over
  feasible cases at the training tolerance:

  | model | val overall | val points | test overall | test points |
  |---|---|---|---|---|
  | labels (ceiling) | 100 | 100 | 100 | 100 |
  | Molmo2-4B bare | 1.5 | 1.7 | 2.1 | 2.3 |
  | Molmo2-4B format | 8.5 | 1.3 | 8.6 | 1.3 |
  | Molmo2-ER bare | 2.4 | 2.6 | 2.5 | 2.8 |
  | Molmo2-ER format | 7.7 | 1.6 | 7.6 | 1.9 |

  Bare prompts never refuse (4B: about half the answers are prose or a distance; ER points
  almost always, median miss about 1.1 m). With the format note both refuse indiscriminately
  (false refusal 50-74%, refusal precision 10-12%), mostly "Target not visible". Tables:
  `<run>/eval/results_{val,test}.md`.
- **Evaluator fix**: the distance to the named spot was rounded to 0.1 mm before the tolerance
  test, which failed one test label by 0.01 mm; it is now compared unrounded (rounded only in
  the record). Re-scoring changed no baseline number.

## Phase 3: outcome-based SFT (started 2026-11-29)

- **Measuring questions (prompt type F)** (`src/msg_data/measure.py`, `scripts/make_measure.py`,
  sheets with `scripts/view_measure.py`), in `<run>/measure.jsonl`, `kind: "measure"`, answers
  "0.85 m" (centimetres). My definitions: clearance at a marked free floor point (only if at most
  5% of the circle out to the nearest obstacle is unseen); floor distance from the robot to a
  marked free point (0.3-6 m); free distance straight ahead to the first obstacle cell (only if
  the floor before it is seen and the obstacle is in view); floor distance between two marked
  free points (`point_gap`: 0.3-4 m apart, 40 px or more apart in the image; each point, with
  probability one half, right beside an obstacle, clearance at most 15 cm, so many pairs sit
  at furniture bases). Two per view; each goes to the kind furthest below an equal share among
  those the view can supply. The second point is `<point2>` in the text and `anchor.px2`.
- **No named-object questions (user decision, 2026-11-29).** A first version also asked about
  named objects (distance, height, gap) from InteriorGS's boxes and names. The user's review
  of a sample sheet found three of six wrong: a desk labelled "wardrobe" (box 0.78 m tall),
  and the measured point on it unclear from the question alone; a plant on a counter whose box
  reaches the floor (height 1.44 m, inflated); a cabinet hidden behind a partition that
  counted as visible because the partition lies inside the cabinet's box. The splat files
  carry no per-object ids, so these errors cannot be caught reliably. The user chose one
  structure for all kinds instead: measured from the robot, at a marked point, or between
  two marked points, all from our own floor geometry. The old set is kept as
  `measure_with_objects.old.jsonl`.
- **Training switch** `train.measure` adds them to training and validation (with/without runs).
- **Validation in training** (`msg_model.train.validate`): decodes a fixed random subset of
  `val.n = 1000` val instructions every `val.every = 1000` steps; waypoint prompts scored with
  the Phase 2 evaluator; `best.pt` = highest share of correct answers (right point at the
  training tolerance, or a refusal where one is due); measuring questions reported by median
  absolute error. `scripts/train.py` is the command line.
- **XYZ encoding** `geo.lambda_max_m = 16.0` (user decision).
- **Overfit check, A3, laptop** (64 training instructions, 200 steps at batch 8 = 25 passes,
  micro-batch 1, lr 1e-4): 14-15 s per step at the 45 W cap, peak 10.7 GB of 12 GB.
- **Overfit check A3 (laptop, 2026-11-29)**: 64 training instructions validated on themselves:
  correct 56% at step 50, 92% at 100, 98.4% at 150 (loss 1.2 -> 0.0004). The first attempt
  slowed from ~20 to 478 s/step after its first validation (generation's cached GPU memory
  spilled into system RAM on the 12 GB laptop GPU); fixed by freeing the cache around
  validation (`msg_model.train`).
- **Full runs (user decisions)**: Vast.ai RTX 5090 (32 GB); names `a3`, `a3_measure` first,
  `a4`, `a4_measure` once A4's overfit check passes; `configs/train_v0.toml` unchanged
  (3,750 steps x 32 = 120k examples, ~1.2 passes over train, ~0.95 with measuring questions).
- **Overfit check A4 (Vast RTX 5090, 2026-11-29)**: same settings; correct 28% at step 50, 86% at
  100, 98.4% at 150 and 200 (loss 1.16 -> 0.0003); 14 min in all (2.3 s/step at micro-batch 1),
  $0.12. Full runs train at about 7.3 s/step (micro-batch 4 x 8): about 8 h per run with validation.

- **Phase 3 results (2026-11-30).** Four runs on Vast RTX 5090s, 3,750 steps each (about 8 GPU-hours,
  ~$4.50 per run); best.pt by val score (a3, a3_measure, a4 at step 3,750; a4_measure at 3,000);
  test predictions by `scripts/predict.py` (AWS g6.xlarge / Vast), scored by `scripts/evaluate.py`.
  Test split (4,932 instructions; correct overall = point in the valid region at the training
  tolerance, or any refusal where one is due):

  | model | overall | points (train tol) | @10 cm | @20 cm | refusal P / R | false accept |
  |---|---|---|---|---|---|---|
  | labels (ceiling) | 100 | 100 | 86.7 | 95.0 | 100 / 100 | 0 |
  | best zero-shot (4B format) | 8.6 | 1.3 | 0.4 | 1.3 | 10 / 73 | 27 |
  | A3 (LoRA, RGB) | 54.6 | 54.7 | 34.9 | 57.0 | 74 / 53 | 47 |
  | A3 + measuring | 52.9 | 53.1 | 33.2 | 56.4 | 75 / 51 | 49 |
  | A4 (LoRA + XYZ) | 74.2 | 75.7 | 70.0 | 74.8 | 77 / 62 | 39 |
  | A4 + measuring | 75.0 | 76.4 | 69.2 | 75.2 | 74 / 62 | 38 |

  The XYZ branch adds ~20 points overall and doubles placement within 10 cm (35% -> 70%); the
  measuring questions change test results by less than the noise (about +/-1.3 points), though
  they teach measuring (val median error 6.5 cm with XYZ, 13 cm RGB). Weakest point: false
  acceptance (pointing where a refusal is due) stays at 38-49%, the target of Phase 4's RFT
  (largest penalty for false acceptance). Tables: `<run>/eval/results_test.md` (`sft_*` rows).
- **Ops lesson:** a background watcher in the Claude session died with two session restarts; the
  test evals started ~4 h after training ended. Long waits should run on a machine that does not
  restart, or be checked on each wake-up.

## Phase 4: reasoning SFT, then RFT (started 2026-11-30)

- **User decisions:** traces written from our geometry with fixed sentence patterns; obstacles
  named (a VLM should say what is in the way); names from SAM 3, our geometry finding the
  obstacles; where SAM 3 and InteriorGS disagree, SAM 3's name with a flag for review; Phase 4
  on the XYZ arm (A4) only.
- **Traces** (`src/msg_data/reasoning.py`, `scripts/make_reasoning.py` -> `<run>/reasoning.jsonl`):
  "Target: ..." (from the prompt); the obstacles that matter, each marked with a point where the
  camera sees it (the nearest obstacle cell to the target, and the nearest one on the other side;
  searched within clearance + tolerance + 30 cm, or 50 cm without a clearance request); the
  clearance at the target and why it is or isn't enough (including "too much of the floor around
  it hidden to check"); the nearest valid spot when the label moved; the most clearance within the
  tolerance for "no valid waypoint"; what hides the target for "not visible" (the surface seen at
  its pixel), or that it is outside the image. Then "Answer: " and the usual answer. Seven cases:
  point, moved, no_valid, outside, hidden_floor, hidden_obstacle, unseen_circle. Trial on 40 scenes:
  every instruction explained; 95% of the obstacles mentioned get a point. Answer length: median
  101 tokens, max 232, so Phase 4 runs use `train.max_seq_len = 1280`, `model.max_new_tokens = 256`.
- **Parsing:** with reasoning, only the text after the last "Answer:" is read (the reasoning has
  its own obstacle points); an output that starts "Target:" without "Answer:" is unparsed.
- **Names:** `scripts/sam3_detect.py` (separate conda env `sam3`: transformers 5.24.1, SAM 3 needs
  it; msg-nav stays on 4.57.1 for Molmo2) asks SAM 3 for the scene's floor-standing InteriorGS
  types plus ~35 common furniture words and records which masks cover each obstacle point;
  `scripts/name_obstacles.py` picks the best word (score >= 0.5), else "an obstacle", and flags
  disagreements with the InteriorGS box at that spot. SAM 3 is gated: the user's Hugging Face
  access was requested 2026-11-30.
- **Training switches:** `train.reasoning` (traces file in the run), `train.init_from` (start
  from a checkpoint's trainable weights, e.g. a Phase 3 best.pt).

### Phase 3 test results (2026-11-30)

Best checkpoints (highest val "correct overall": a3, a3_measure, a4 at step 3,750; a4_measure at
3,000) on the 4,932 test instructions (held-out scenes), scored with `scripts/evaluate.py`
(`<run>/eval/sft_*`, table `<run>/eval/results_test.md`). Evaluations ran on AWS g6.xlarge
(a4, a4_measure, a3_measure) and a Vast RTX 5090 (a3), about an hour each.

| model | correct overall | points @train tol | @10 cm | @20 cm | refusal P / R | false refusal | median miss to region / named |
|---|---|---|---|---|---|---|---|
| labels (ceiling) | 100 | 100 | 86.7 | 95.0 | 100 / 100 | 0 | - |
| best zero-shot (4B format) | 8.6 | 1.3 | 0.4 | 1.3 | 10 / 73 | 74 | 75 / 95 cm |
| a3 (RGB) | 54.6 | 54.7 | 34.9 | 57.0 | 74 / 53 | 2.1 | 8 / 21 cm |
| a3_measure | 52.9 | 53.1 | 33.2 | 56.4 | 75 / 51 | 1.9 | 9 / 21 cm |
| a4 (RGB + XYZ) | 74.2 | 75.7 | 70.0 | 74.8 | 77 / 62 | 2.1 | 6 / 8 cm |
| a4_measure | 75.0 | 76.4 | 69.2 | 75.2 | 74 / 62 | 2.5 | 7 / 9 cm |

- XYZ adds about 20 points overall and doubles success at a strict 10 cm (70% vs 34%).
- Measuring questions: no reliable effect on waypoints (test -1.7 for A3, +0.8 for A4; val had
  +2.7 / -0.2); their own median error is 6.5 cm (A4) and 13 cm (A3) on val.
- The main remaining failure is false acceptance (pointing where a refusal is due): 38-49% of
  infeasible cases. False refusals are rare (about 2%). Wrong points are mostly near misses
  (median 6-9 cm from the valid region).

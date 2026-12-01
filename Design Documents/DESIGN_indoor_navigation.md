# Design: Metric Spatial Grounding for Indoor Navigation Waypoints

> **Status:** Ideation. Nothing here is final.
>
> **Rules for Claude / other agents editing this file**
> - Everything here must come from the user's own thoughts, as given in conversation. Do **not** add your own content unless the user approves it.
> - Your job is to **refine and structure**: fix wording, group related points, move ideas from the Thoughts section into the right design section when asked, merge duplicates.
> - Leave sections empty rather than filling them in.

---

## Thoughts (scratchpad)

Ad hoc points while reading papers or thinking through the design. Unsorted and not yet decided. Optionally tag where an idea came from, e.g. `[RoboTracer]`, `[architecture]`, `[data]`.

-

---

## 1. Goal and motivation

## 2. Task definition

### What the model outputs

- **A single waypoint: a pixel (u, v) on visible floor.**
  - With sensor depth, (u, v) converts directly to a 3D point.
  - Keeps the single-point output and Molmo's native pointing format.

### Coordinate frame and what "ahead" / distance mean

- **"Ahead" is relative to the viewer, on the floor plane:** the camera's forward direction projected onto the floor.
- **Distances are measured from the point on the floor directly below the camera.**
- **The floor plane is exact in InteriorGS** (height 0 in the scene). For real data later it comes from depth, so labels need no extrinsic calibration. How the floor plane is found: see Section 4, Label generation.

### Clearance

- **Clearance is a distance on the floor plane,** from the waypoint to the nearest obstacle's footprint.
- **Obstacle = any geometry between 5 cm above the floor and robot height (1.0 m).** Overhangs above the floor (e.g. table tops) count.
  - **Why 5 cm, not 2 cm:** 2 cm is too small to count as an object; noise on the floor alone could make something an obstacle.
  - **Why 1.0 m:** matches InteriorGS's occupancy map (0.1–1.0 m band), so the obstacle map can be cross-checked against it.
- **Rugs are traversable, so they count as floor.**
- **v0 treats the robot as a point.** Add a robot radius later.
- **Minimum clearance in prompts: 10 cm,** for both global and per-object clearances. Two reasons:
  - **Resolution.** On a floor viewed at a shallow angle, one pixel covers about 1.4 cm at 3 m and about 4 cm at 5 m (640 px image, 60° field of view, camera 1.2 m high). Smaller clearances are only a pixel or two.
  - **Practical robotics.** 2–3 cm is far too small a clearance for navigation anyway.

### Visibility

- **Only label what the camera can see.** The whole clearance disc around the waypoint must be visible floor, so a label never depends on objects outside the view.
  - **Except the bottom of the image, which is basically the robot itself.** No clearance is needed from the robot, so the floor between the robot and the bottom edge of the image doesn't need to be visible.
  - **Up to 5% of the clearance disc may be unseen** (off the sides or top of the image, or hidden behind something). If more is unseen, but obstacles alone would allow a waypoint, the answer is "Target not visible".

### Valid region (many correct answers)

- **A prompt defines a region of valid floor, not one point.** E.g. "1 m ahead, 20 cm clearance" is satisfied by many points.
- **Position tolerance for labels and refusals: 10% of the named distance, at least 10 cm.** A valid point within it answers the prompt; if none exists, the answer is "No valid waypoint". Clearance is never relaxed.
  - **Why:** matches how errors grow with distance (one floor pixel covers about 4 cm at 4 m) and how loosely people mean far distances; keeps far examples (fewer refusals far away).
- **SFT target:** see Section 4, Label generation.
- **Evaluation:** see Section 7.
- **Phase 4 (RFT over the whole region):** to be thought through later.

### Distance range

- **Train on the full distance range we evaluate on.** Why: in the tabletop project, the learned arms failed to extrapolate beyond the training range (trained on 2–25 cm, failed on 26–40 cm).
- **Range: 0.5–4 m.** A valid waypoint (10 cm clearance) exists in 93–99% of views at 0.5–3 m and 84% at 3–4 m.

### Infeasible requests

- **Train the model to refuse; don't filter infeasible requests out.**
  - **Why:** on a real robot you want it to say "no valid waypoint" so the planner can react. If infeasible cases are filtered out of training, they're out of distribution at test time, and the model will likely give a garbage point instead.
- **"Target not visible" = the named spot is free floor the camera can't see** (hidden behind something, or outside the image), **or too much of the area around it is unseen** (more than 5% of the clearance disc). "No valid waypoint" = the spot is in view or covered by a visible obstacle, but no valid point exists near it.
- **Occluded targets get a separate "not visible" answer.** This keeps "I can't see the target spot" distinct from "no valid waypoint", which means the spot is visible but blocked.
- **Share of refusal examples in the training data: start at 10%.** That is, about 10% of training examples should have a refusal as the correct answer. Tune this share based on validation results (see Section 7).
- **Use near-misses as negatives,** e.g. 18 cm of clearance available when 20 cm is asked. Pair each with a near-feasible positive from the same scene, so the model has to measure rather than guess.

## 3. Prompt types

- **General rule: every prompt carries a metric quantity.** The whole project is metric spatial grounding, so the metric relation is what we're trying to teach. Non-metric navigation prompts (e.g. "at the end of the hallway") are something the existing model should already handle, so we don't train on them.

### Included (v0)

- **A. Relative to the robot.**
  - "Place a waypoint 1 m ahead." / "2 m ahead and 50 cm to the left."
  - "1.5 m ahead, 30° to your right."
  - "As far ahead as possible while keeping 30 cm from obstacles."
- **B. Relative to an object (metric versions only).**
  - "50 cm in front of the sofa." / "40 cm to the left of the table."
  - "1 m past the coffee table."
- **C. Approaching a goal (metric versions only).**
  - "Leading up to the door, about 50 cm from it."
- **D. Clearance modifiers** (attach to A–C).
  - A global clearance: "keep 20 cm from all obstacles."
  - A per-object clearance: "and 15 cm from the chair itself". The 10 cm minimum applies here too.
  - "Keep 1 m away from the person."
- **G. Infeasible requests:** answer "no valid waypoint" (details in Section 2, Infeasible requests).
- **First dataset: A, D and G.** B, C and the auxiliary QA (F) come next.
- **Wording: templates with a few phrasings for now;** paraphrases later.
- **Angles are polar:** "1.5 m ahead, 30° to your right" means 1.5 m from the robot, in the direction 30° right of straight ahead.
- **"As far ahead as possible" waits** for a later dataset; it needs its own definition.
- **Numbers in prompts:** distances ahead in 0.1 m steps, sideways offsets in 10 cm steps, angles in 5° steps, clearances in 5 cm steps.
- **First-dataset mix:** A1 / A2 / A3 in equal thirds; about half of the waypoint prompts carry a clearance modifier; 8 prompts per view (about 115k training examples).
- **Refusals: 7% "no valid waypoint" and 3% "not visible"** (of the 10%).

### Not included

- **Non-metric prompts from A–C,** e.g. "at the end of the hallway", "just before the rug", "on the far side of the table". The existing model should already handle these.
- **E. Checking free space** (e.g. "the largest open area in view"). No need for it.

### Later / maybe

### Auxiliary metric QA

- **F. Measuring questions, metric only** (answers are text, not points):
  - "How far is this point from the nearest obstacle?"
  - "How far ahead is the floor free?"
  - "How wide is the gap between the sofa and the table?"
  - "Distance from the camera to the chair?" / "Floor distance between the chair and the door?"
  - "How tall is the table?"
- **Probably: RoboRefer-style questions for pointing practice.**

## 4. Data

### Source (sim / real)

- **For now: InteriorGS.** 1,000 indoor scenes as 3D Gaussian splats (hand-designed, rendered photorealistically, then reconstructed as splats), with floor plans, occupancy maps and 3D object boxes.
  - **All indoor scene types are in,** not only homes (also offices, shops, restaurants, ...).
  - **Terms:** non-commercial research only, no redistribution.
- **First dataset: 16 views per scene** (about 14k training views).
- **Dropped: Habitat-Sim with HSSD and HM3D.** The renders aren't usable:
  - **HSSD** looks super animated, like a game from 20 years ago.
  - **HM3D** has clunky meshes, with holes.
- **After the first-pass proof of concept: add real RGB-D data to training** (ScanNet++, ARKitScenes, CA-1M).
  - **Why it's worth it:** a great data source. Being real, it brings sensor noise and other issues we'll have to deal with, which matters from an application point of view.
  - **Why not in the first pass:**
    - It takes some effort, and I want to go step by step. Get the proof of concept and baseline in sim first, then add these complications on top.
    - **Sensor noise would confound debugging.** If issues come up, we wouldn't know whether they're caused by the noise or by a fundamental flaw in our architecture or method. Clean sim data rules out the noise first.

### Label generation

- **InteriorGS: the floor plane is exact** (height 0 in the scene), so no floor mask or RANSAC is needed.
  - **Obstacles come from the scene's 3D Gaussian splats** (their positions in the obstacle band), not from the rendered depth. Rendered depth gives false obstacles near low cameras and misses the undersides of tables and seats.
  - **What the camera sees still comes from the rendered depth,** except where depth reads an obstacle but the 3D splats are empty there and along the line of sight down to the floor: that's depth noise, so it counts as floor.
  - **Depth readings below the floor count as floor.** Shiny floors' reflections show up as geometry below the floor; the floor is solid, so the ray hit it.
- **Floor plane for real RGB-D data (later): segment the floor with a mask first, then fit RANSAC to it.**
  - **The problem with RANSAC alone:** `fit_plane` on the whole point cloud can lock onto other large flat surfaces. For example, a big white tabletop could get flagged as the floor.
  - **Primary approach: dataset floor masks.** Many of the datasets we plan to train on already label the floor in their segmentation masks. Take the floor mask, then run RANSAC on only those points.
  - **RANSAC acts as a check.** The floor looks well segmented in these datasets, but there's no harm in checking. It catches small parts of a chair or table that were wrongly included in the floor mask.
  - **Fallback when a dataset has no floor mask:** run the image through SAM3 or another promptable segmentation model to get the floor. The RANSAC check after it is particularly important in this case.
  - **Not needed yet.** InteriorGS gives the floor exactly, so we don't need a SAM3 pipeline straight away. Keep it as an option to implement if and when needed.
- **SFT target: nearest valid point to the nominal spot.**
  - A prompt like "1 m ahead, 20 cm clearance" defines a valid *region* of floor, but SFT needs one label point. Rule: compute the nominal spot the prompt names without the clearance constraint. If it's valid, that's the label. Otherwise use the closest valid point to it.
  - **Alternative (not chosen):** a max-clearance point, the most central point in the region.
  - **Doubt: is there really an averaging problem with a token-generation model?** Mostly no. Cross-entropy on tokens learns a distribution and doesn't regress to the mean the way an L2 regression head does. A deterministic rule is still better, because random labels within the region would:
    - let digit-by-digit decoding mix modes (e.g. the first digit from one mode, later digits from another), which can produce a point outside the region;
    - spread probability mass across the region, giving less confident, noisier learning;
    - teach only "somewhere around here" instead of the precise metric relation;
    - make evaluation against the label less meaningful.
  - Known downside: labels sit on the clearance boundary, so small errors can fall outside the region.
  - Evaluation still counts *any* point in the region as a success. In Phase 4, RFT can reward the whole region.

### Splits

- **By scene, random: 900 train / 50 validation / 50 test.** InteriorGS has no official split.

## 5. Model and architecture

### Base model

- **Keep Molmo2-4B** (about 4.8B parameters, slightly above the 2–3B target).
  - **Why:** the whole tabletop-project stack is already built and verified against it: LoRA module names, the XYZ processor tested against Molmo's crops, and the zero-init identity test. Switching models would throw that away for little gain.
- **Also run Molmo2-ER zero-shot on this task.** It's an embodied fine-tune of the same architecture, trained on RoboPoint and RefSpatial data, so it may be a better starting point for spatial tasks.

### Depth / point-map input

### LoRA setup

## 6. Training

### Phase 3: outcome-based SFT

- Phase goals and checkpoint: see Section 9. Training details go here.

### Phase 4: reasoning (SFT + RFT)

- Phase goals: see Section 9. Training details go here.

## 7. Evaluation

### Metrics

- **Success = the predicted point falls inside the valid region.** Mask-based scoring like RoboRefer's, except the mask is computed from the prompt's metric constraints.
- **Report success at several tolerances** (e.g. 5, 10 and 20 cm, and 5, 10 and 20% of the distance), not only the training one, so a stricter reading is always visible.
- **Also report, when the point misses:**
  - distance error;
  - clearance shortfall (how much less clearance than asked).
- **Score refusals separately from pointing accuracy.**
  - **Why:** a single success rate hides bad refusal behaviour. A model that refuses whenever a feasible case is hard, or one that never refuses at all, can both still post a decent overall number.
  - **Four outcomes per example:**

    | | Model gives a point | Model refuses |
    |---|---|---|
    | **Feasible** | Correct if in valid region, else wrong | False refusal (too cautious) |
    | **Infeasible** | False acceptance (unsafe) | Correct refusal |

  - **Report:**
    - **Refusal precision:** of all the times the model refused, the fraction where refusing was correct. Low precision means it gives up on solvable requests.
    - **Refusal recall:** of all truly infeasible cases, the fraction the model refused. Low recall means it points into blocked space, the unsafe case.
    - **Pointing accuracy on feasible cases,** computed two ways: only over cases where the model gave a point, and over all feasible cases, so false refusals still count against it.
    - **"Not visible" as its own class,** with its own precision and recall, plus how often it's confused with "no valid waypoint".
  - **Uses:**
    - **Tuning the training-data refusal share.** If false refusals rise, there are too many refusal examples; if false acceptances rise, there are too few.
    - **Comparing arms.** If the XYZ arm (A4) has better refusal recall than RGB-only (A3), that shows depth helps the model measure that the clearance isn't there.
    - **Near-miss breakdown.** Report refusal recall by how close each case was to feasible, to check the model is actually measuring rather than only spotting obviously blocked scenes.
    - **Phase 4 RFT reward.** Reuse the same four outcomes as the reward, with the largest penalty for false acceptance.

### Baselines and arms

### Test sets

## 8. Compute and timeline

- **Available compute:**
  - **Main machine:** a laptop with an NVIDIA RTX 5070 Ti Laptop GPU, only 12 GB of VRAM.
  - **RTX 4090:** rarely available for training.
  - **AWS:** about $300 of credits.
- **AWS:**
  - **GPU quota increase:** already approved.
  - **To do:** set up AWS for training.

### Repository

- **New repo:** `~/code/metric-spatial-grounding-for-navigation` (this repo). The old `~/code/metric-spatial-grounding` repo stays frozen as the record of the tabletop project.
- **Set it up once the plan is ready.** Seeding plan:
  1. Copy `msg_model` as-is, with its tests. The zero-init identity test and the processor tests protect the verified XYZ integration.
  2. Copy the geometry and evaluation utilities, then adapt them from the table plane to the floor plane and occupancy-based clearance.
  3. Write the data side fresh for InteriorGS. The Isaac code (`msg_data/sim/`) doesn't carry over.
  4. ~~Move `research/` (papers and `paper-notes.md`) and this design doc into the new repo.~~ Done 2026-11-28.
  5. Write a new `CLAUDE.md` for the new env and layout.
- **Not doing:** importing the old repo as a pip package. Both codebases will keep changing.

## 9. Plan and phases

Each phase builds something for the new repo and ends with a clear checkpoint. Training details for Phases 3 and 4 go in Section 6.

### Phase 0: Repo and infrastructure

- Seed the new repo (seeding plan in Section 8).
- Download InteriorGS.
- **Check rendering early, both in WSL and on AWS.**
- Set up AWS for training.
- **Done when:**
  - the copied `msg_model` tests pass in the new env;
  - one InteriorGS scene renders RGB and depth;
  - a short dummy training job runs on AWS.

### Phase 1: Data pipeline (InteriorGS → labelled examples)

- **Capture:**
  - load scenes;
  - sample camera poses in free space inside rooms (height, pitch, heading);
  - **vary the camera:** height 0.8–1.0 m (never above the robot's top), tilt 15–45° down, horizontal field of view 60–90°;
    - **Why not lower:**
      - **Holes:** low cameras leave more holes in the visible floor from depth noise.
      - **Less variation for the initial baseline.** Views at 0.8–1.0 m look very different from views at 0.5 m.
  - render RGB and depth.
- **Geometry:**
  - floor plane: exact from InteriorGS;
  - build an obstacle footprint map from the height band (5 cm to 1.0 m), from the scene's 3D splats, cross-checked against InteriorGS's occupancy map;
  - compute a clearance map and a visibility mask.
- **Labels:**
  - generate v0 prompts (Section 3);
  - compute each prompt's valid region;
  - pick the SFT target (nominal spot, else the nearest valid point);
  - add refusal and "not visible" examples (10%) and near-miss negatives;
  - generate the auxiliary metric QA.
- **Splits:** by scene, so test scenes are never seen in training (900 / 50 / 50).
- **Done when:**
  - unit tests on the label geometry pass;
  - an overlay viewer shows waypoint, valid region and clearance on sampled images, and they look right;
  - a first dataset is written to disk.

### Phase 2: Evaluation harness and baselines

- **Evaluator:**
  - valid-region success, distance error and clearance shortfall;
  - refusal precision and recall, plus the "not visible" class.
- **Baselines:**
  - zero-shot Molmo2-4B and Molmo2-ER, each asked two ways: the bare instruction (what the trained model sees), and the instruction plus a note on the allowed answers (so a model that has never seen the refusal sentences gets a fair chance to refuse);
  - no geometric baseline: little value, few papers do one, and the labels are the ground truth anyway.
- **Distance error on a miss:** to the nearest valid point (main number), and to the named spot.
- **Splits:** develop on val; the baseline table is run once on test.
- **Why before training:** the evaluator defines what success means. The baselines show whether the task is hard enough to need training, and where geometry alone already wins.
- **Done when:** there's a baseline results table.

### Phase 3: Outcome-based SFT (the proof of concept)

- Train LoRA on RGB only, and LoRA + XYZ branch, with the auxiliary QA mixed in.
- Run an overfit check on a tiny subset first, then the full runs on AWS.
- **Done when:** RGB-only vs XYZ is compared against the baselines on held-out scenes.

### Phase 4: Reasoning (SFT, then RFT), later

- Reasoning chain: identify obstacles, treat them as references, measure, then place the point.
- RFT rewards: the valid region plus the refusal outcomes. RoboRefer-style process rewards would be on the measured distances.

### Future (after the proof of concept)

- Real RGB-D data (ScanNet++, ARKitScenes, CA-1M) with sensor noise.
- A robot radius instead of a point robot.
- Traces instead of single points.

### How the work can overlap

- Phase 2's evaluator only needs label files in the right format, so it can be built alongside Phase 1.

## 10. Risks

## 11. Open questions


## 12. Decisions log

| Date | Decision | Why |
|---|---|---|
| 2026-11-27 | Waypoint = one (u, v) pixel on visible floor | Converts to 3D with sensor depth; keeps Molmo's pointing format |
| 2026-11-27 | Clearance measured on the floor plane to obstacle footprints; point robot in v0 | Simple, well-defined label |
| 2026-11-27 | Minimum clearance 10 cm, global and per-object | Floor resolution, and smaller clearances aren't practical for navigation |
| 2026-11-27 | Label only what's visible (whole clearance disc on visible floor) | Labels never depend on unseen objects |
| 2026-11-27 | Success = point inside valid region, plus distance error and clearance shortfall | Many points are valid answers |
| 2026-11-27 | Train on the full evaluated distance range | Tabletop arms failed to extrapolate past the training range |
| 2026-11-27 | Floor plane = RANSAC on the dataset floor mask; SAM3 fallback only if needed | RANSAC alone can pick other flat surfaces; starting datasets already have floor masks |
| 2026-11-27 | SFT target = nominal spot if valid, else nearest valid point to it | Deterministic label; random points in the region would make learning noisier |
| 2026-11-27 | Train refusals ("no valid waypoint", separate "not visible"); start at 10% of examples, with near-miss negatives | Filtered-out infeasible cases would be out of distribution and get garbage points |
| 2026-11-27 | Prompt types v0: robot-relative, object-relative, goal approach, clearance modifiers, infeasible; plus metric measuring QA as auxiliary. No free-space checks | Every prompt must carry a metric quantity; non-metric prompts are already handled by the base model |
| 2026-11-27 | Data source for now: Habitat-Sim + HSSD and Habitat-Sim + HM3D-Semantics (replaced 2026-11-28) | Low effort; enough for a proof of concept and baseline |
| 2026-11-27 | Real RGB-D data (ScanNet++, ARKitScenes, CA-1M) left out of the first pass; add to training after the proof of concept | Takes effort; go step by step; sensor noise would make it unclear whether failures come from the noise or from the method |
| 2026-11-27 | Base model: Molmo2-4B; also run Molmo2-ER zero-shot | Existing stack is verified against Molmo2-4B; ER may be a better spatial starting point |
| 2026-11-28 | New repo (`metric-spatial-grounding-for-navigation`), seeded by copying reusable code; old repo frozen | Old repo is the tabletop project's record; tabletop assumptions run deep; Habitat likely needs its own env |
| 2026-11-28 | Phases: 0 repo/infra, 1 data pipeline, 2 evaluator + baselines, 3 outcome SFT, 4 reasoning (later) | Each phase builds something for the new repo with a clear checkpoint; evaluator and baselines come before training |
| 2026-11-27 | Score refusals separately (precision/recall, four-outcome table) from pointing accuracy | A single success rate hides over- or under-refusing |
| 2026-11-28 | Data source: InteriorGS, all indoor scene types; Habitat-Sim (HSSD, HM3D) dropped | HSSD and HM3D renders aren't usable: HSSD looks like a 20-year-old game; HM3D meshes are clunky, with holes |
| 2026-11-28 | InteriorGS labels: exact floor plane (height 0); obstacles from rendered depth (replaced the same day) | Clean floor, and obstacles follow real shapes |
| 2026-11-28 | Obstacle band 5 cm to robot height 1.0 m; rugs count as floor | 2 cm is too small (floor noise could become obstacles); rugs are traversable; 1.0 m matches InteriorGS's occupancy map for cross-checking |
| 2026-11-28 | Camera varied: height 0.5–1.0 m, tilt 15–45° down, field of view 60–90° (height narrowed the same day) | Metric reasoning not tied to one robot; camera never above the robot's top |
| 2026-11-28 | Splits: random by scene, 900 / 50 / 50 | InteriorGS has no official split |
| 2026-11-28 | Obstacles from the scene's 3D splats; visible floor from rendered depth; depth below the floor counts as floor | Rendered depth gave false obstacles near low cameras and missed undersides of tables and seats; shiny-floor reflections read as below the floor |
| 2026-11-28 | Where depth reads an obstacle but the 3D splats are empty (spot and line of sight to the floor), count it as floor | Depth noise left holes in the visible floor; a waypoint's whole clearance circle must be visible floor |
| 2026-11-28 | Camera height narrowed to 0.8–1.0 m | Low cameras leave more holes in the visible floor; less variation for the initial baseline (views at 0.5 m look very different from 0.8–1.0 m) |
| 2026-11-29 | Distance range 0.5–4 m | A valid waypoint exists in almost every view up to 3 m and in most up to 4 m |
| 2026-11-29 | First dataset: prompt types A, D and G; B, C and F next | |
| 2026-11-29 | Prompt wording: templates with a few phrasings now; paraphrases later | |
| 2026-11-29 | First dataset: 16 views per scene (about 14k training views) | |
| 2026-11-29 | Angle prompts are polar; "as far ahead as possible" left for later | |
| 2026-11-29 | "Target not visible" when the named spot is hidden or out of view; otherwise "No valid waypoint" | Matches 'can't see the spot' vs 'spot visible but blocked' |
| 2026-11-29 | Prompt numbers: 0.1 m ahead, 10 cm sideways, 5° angles, 5 cm clearances | |
| 2026-11-29 | Position tolerance 10% of distance (at least 10 cm) for labels and refusals; evaluation reports several tolerances | Fair at every distance and keeps far data; reporting several tolerances keeps a strict reading visible |
| 2026-11-29 | Refusals split 7% "no valid waypoint" / 3% "not visible" | More practice on the measuring-heavy refusal |
| 2026-11-29 | First-dataset mix: about half the prompts with a clearance modifier; A1/A2/A3 equal thirds; 8 prompts per view | |
| 2026-11-29 | The floor between the robot and the bottom edge of the image needn't be visible for a clearance disc | The bottom of the image is basically the robot itself; no clearance is needed from the robot |
| 2026-11-29 | Up to 5% of a clearance disc may be unseen; beyond that, "Target not visible" (if obstacles alone would allow a waypoint) | |
| 2026-11-29 | A spot inside an obstacle the camera sees from the front (the floor from that surface to the spot is all occupied) counts as seen: "No valid waypoint", or a nearby valid point within the tolerance; cases where that trace passes a floor-plan wall are flagged and kept | A sofa or wall seen from the front is the thing on the spot, not something hiding it |
| 2026-11-29 | Phase 2 baselines: zero-shot Molmo2-4B and Molmo2-ER, with the bare instruction and with a note on the allowed answers; no geometric baseline | Little value in a geometric baseline; few papers do one; the labels are the ground truth |
| 2026-11-29 | Distance error on a miss: to the nearest valid point (main), and to the named spot | How far from right, plus habits like stopping short |
| 2026-11-29 | Develop on val, report the baseline table on test | |
| 2026-11-29 | Phase 3: build the auxiliary measuring questions now and train with and without them (in parallel on AWS if worthwhile) | Building them is quick; the comparison shows whether they help |
| 2026-11-29 | Measuring questions: clearance at a point, distance to a point, free distance ahead, and object questions (distance, height, gap); 20% of training examples | |
| 2026-11-29 | Measuring questions: no named objects; one structure, measured from the robot, at a marked point, or between two marked points (replaces the object questions) | InteriorGS object names and boxes are sometimes wrong (a desk labelled wardrobe, a plant box reaching the floor, a hidden cabinet), and "distance to the desk" doesn't say which point |
| 2026-11-29 | XYZ branch: longest wavelength 16 m (was 4 m in the tabletop project) | Indoor depths reach about 10 m; nothing should repeat within a view |
| 2026-11-29 | Trained model = the checkpoint with the most correct answers on a fixed 1,000-instruction val subset (checked every 1,000 steps) | Guards against overtraining |
| 2026-11-29 | Overfit check on the laptop | Free and immediate while the evaluation runs on AWS |
| 2026-11-29 | Full training on Vast.ai RTX 5090s: A3 with and without measuring questions first, A4 pair after its overfit check; 3,750 steps (batch 32) for every run | Same steps for a fair with/without comparison; the 5090 is about as cheap per run as a 4090, sooner, with more memory |
| 2026-11-30 | Phase 4 reasoning traces written from our geometry with fixed sentence patterns (not LLM-written) | Every number exact, free, quick to build |
| 2026-11-30 | Phase 4 reasoning names the obstacles (e.g. "the sofa 1.8 m ahead") | Naming what is in the way is what justifies a VLM over a geometry-only method |
| 2026-11-30 | Phase 4 (reasoning SFT, then RFT) on the XYZ arm (A4) only | Deadline; A4 is far ahead of A3 at step 1,000 (68% vs 39% correct) |
| 2026-11-30 | Obstacle names from SAM 3: our geometry finds the obstacles; SAM 3, asked with the scene's InteriorGS object types plus common furniture words, names each by the outline covering it; no confident outline gives "obstacle"; where SAM 3 and InteriorGS disagree, SAM 3's name is used and the example is flagged for review | InteriorGS names and boxes are sometimes wrong; SAM 3 looks at the actual image |
| 2026-11-30 | Phase 4 reasoning SFT: two A4 runs, one from scratch and one from the Phase 3 A4 + measuring best checkpoint; no measuring questions in Phase 4 | Clean answer-only vs reasoning comparison, plus the quicker path from a trained model; measuring questions made no clear test difference in Phase 3 |

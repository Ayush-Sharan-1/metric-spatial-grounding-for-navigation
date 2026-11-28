# Paper Notes

My own thoughts on each paper in this folder.

> **Rules for Claude / other agents editing this file**
> - Everything here must come from the user's own thoughts, as given in conversation. Do **not** add your own summaries, opinions, or content taken from a paper that the user did not say.
> - Your job is to **refine and structure**: fix wording, group related points, put them under the right paper and section, merge duplicates, and keep the formatting consistent.
> - Keep the user's meaning. If a thought is unclear or seems to contradict an earlier note, ask; don't guess or "correct" it.
> - Leave sections empty rather than filling them in. Add a new paper section only when the user gives thoughts on that paper.

---

## RoboRefer

**File:** [RoboRefer.pdf](RoboRefer.pdf)

### One-line takeaway

### Relevant to my project

- **Overall: quite relevant.** It does spatial reasoning with depth as an input, which makes it *metric* spatial reasoning.
- **Domain transfer looks small.** It isn't applied to navigation, but the method should carry over directly with a domain change.
- **SFT → RFT training pipeline** is a big advantage.
- **Reasoning + metric-sensitive process reward.** I particularly like that the reward is metric-sensitive and that it rewards the *process*, not just the outcome.
  - This fits the "keep a distance from obstacles" idea well. The model can reason step by step through where the obstacles are, take a reference point, compute distances, and find a point at the required distance.
- **Interpretability.**
  - Plain pointing (e.g. Molmo) is hard to interpret. A reasoning-based structure adds interpretability.
  - This matches why I chose waypoints over trajectory generation or direction outputs. A waypoint is interpretable on its own, and other methods can plan the trajectory to it.
  - With reasoned waypoints, I can see where things went wrong.

### Not relevant

- **Domain.** Heavy focus on manipulation and tabletop scenes, which isn't relevant to navigation.
- **Reasoning + RFT, at least early on.** It's probably too hard to implement at the start of the project.
  - Plan: start with a simple outcome-based approach that can be up and running quickly.
  - Later: move to the reasoning-based approach, which brings in RL and more complexity.

### Interesting (even if not relevant)

- Models that don't point natively can be fine-tuned to output (x, y) points the way Molmo does. RoboRefer shows this with NVILA as the base model.

### Results: what matters and how convincing

- **The benchmarks don't match our task.** I treat them as evidence about which methods work, not as numbers to compare against. Since the tasks are related, these methods will hopefully carry over into our architecture or recipe.
- **Methods supported by a decent margin:**
  - RFT generalizes better than SFT.
  - Depth helps, especially for multi-step reasoning.
  - Process reward helps.
  - A dedicated depth encoder beats a shared one.
- **Scoring is pixel-mask based, not metric.** A predicted point counts as correct if it lands inside the ground-truth mask, so no distance error is measured. Metric grounding isn't a key focus of these benchmarks.
- **RFT was only run at 2B.** That's fine, because I'll likely be using small models too, given my compute limits.

### Open questions / doubts

---

## SpatialPoint

**File:** [SpatialPoint.pdf](SpatialPoint.pdf)

### One-line takeaway

- **Not a paper to pay much attention to; credibility is a concern.**
  - It hasn't been published at any reputed venue, isn't from a reputed group, and seems to be internship work.
  - If it were really good, I'd expect it to have gone to a conference or other publication. Instead it's still a preprint with no citations after being up for a while.

### Relevant to my project

### Not relevant

### Interesting (even if not relevant)

### Results: what matters and how convincing

### Open questions / doubts

---

## HiSpatial

**File:** [HiSpatial.pdf](HiSpatial.pdf)

### One-line takeaway

### Relevant to my project

- **Point-map input: the most important contribution for us.** The way they incorporate depth into the VLM is something we should borrow.
- **Data curation, especially Levels 0 and 1.**
  - It isn't a pointing model, but it does a lot of metric spatial grounding. Levels 0 and 1 are the most useful parts for our use case.
  - Look at how they curate Level 0 and 1 data, and see whether it can be adapted for our use case.
  - Option: use their data as is to give our model better metric reasoning in general, then fine-tune on top of that for our pointing task.
    - Caveat: only part of the data is public, about 1.2M of ~5M images ([HF dataset](https://huggingface.co/datasets/lhzzzzzy/HiSpatial-Data)): ~1M Objects365 images with MoGe-2 point maps and ~200K CA-1M images with GT depth. The ~3.8M KosMos-2 web images and the QA-generation code aren't released, so "as is" means that subset only.
- **Data curation pipeline.** Worth looking into, particularly how they generate depth information with MoGe-2.
- **Perspective Fields and the gravity-aligned frame.** This is important because it creates a consistent frame.

### Not relevant

- **Level 3 (abstract spatial reasoning).** Probably not relevant at all for our use case.
- **Output format.** It isn't a pointing model; it mainly outputs text.

### Interesting (even if not relevant)

### Results: what matters and how convincing

- **The point-map depth input improves quantitative results.**

### Open questions / doubts

- **How well does it handle real sensor depth?** Most of the training point maps come from MoGe-2, and real ground-truth depth doesn't seem to improve the model much over MoGe-2.
  - Benchmark ground-truth point maps score about the same or slightly better than MoGe-2 (SpatialRGPT 81.46 vs 79.28; QSpatial-ScanNet 84.12 vs 84.17), and ~200K CA-1M training images use GT depth.
  - Untested: noisy or incomplete depth straight from a sensor, or from cameras different from ScanNet / CA-1M.

---

## RoboTracer

**File:** [Towards Spatial Trace with Reasoning in VLM's for Robotics.pdf](<Towards Spatial Trace with Reasoning in VLM's for Robotics.pdf>)

### One-line takeaway

- **Directly relevant, but mostly enhancements and additions to our work.** Most of it is a nice-to-have, not something I want to focus on right now.

### Relevant to my project

- **3D spatial measuring as intermediate reasoning steps.** Directly applicable: we want waypoints to keep clearance from objects. Measuring real quantities and using them as reasoning steps will be very useful for that.
- **Reasoning steps that refer to reference objects: build on this for obstacles.** Make obstacle handling part of the overall reasoning chain:
  1. Identify potential obstacles.
  2. Treat them as references.
  3. Reason about where the waypoint goes with respect to those references (e.g. the distance to keep from each).

### Not relevant

- **Their collision-awareness.** Not that great for us. The intermediate waypoints mostly mimic collision-free trajectories; the model doesn't reason through the obstacles or measure out a distance from them. I want waypoints placed by reasoning about keeping a certain distance from different objects.
- **Outputting a sequence of points (a trace).** Definitely useful for indoor navigation and a future goal, but too ambitious given my constraints (mainly time, also compute). I'm sticking to single 2D points.
- **Universal spatial encoder (any mix of intrinsics, poses, absolute depth, or RGB alone).** Nice to have, but at this stage I'm assuming point maps are given, as in HiSpatial.
- **Scale token / scale decoder.** Not needed, since we assume real depth input from a depth sensor.
- **RFT reward extensions.** These are for traces; since we output a single point, I'd rather refer to RoboRefer's rewards.

### Interesting (even if not relevant)

### Results: what matters and how convincing

- **Metric measuring benchmarks (Q-Spatial, MSMU): not that relevant for us.** RoboTracer is evaluated on them with RGB only, so they really test whether a model can gauge scale and approximate dimensions from RGB alone. That's probably why the metric is so lenient: a prediction counts if it's within 0.5–2× of the ground truth.

### Open questions / doubts

---

## Cross-paper thoughts

<!-- Comparisons, recurring themes, and ideas that span several papers. -->

### What to borrow from where

- **Training recipe: from RoboRefer.**
  - The SFT → RFT pipeline, plus the metric-sensitive process reward.
  - The way it breaks the answer into multiple thinking steps and then a final answer. I think that's really good.
  - Our pointing model could do the same: think, give a reason, then give a point. That gives us pointing plus interpretability.
- **Depth incorporation: from HiSpatial.**
- **Dataset: not sure yet.**
  - RoboRefer: probably not much to take. It's mostly manipulation and on-desk setups, so most of it falls outside our domain (indoor navigation).
    - It is indoors, but a niche within that: things on tables and desks. It doesn't show much of the ground or the kind of scenes a robot would navigate through.
  - HiSpatial: we could use its dataset, but it needs a closer look.

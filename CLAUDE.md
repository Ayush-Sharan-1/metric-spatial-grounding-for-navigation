# metric-spatial-grounding-for-navigation

Metric spatial grounding for indoor navigation waypoints: InteriorGS data (3D Gaussian splats),
Molmo2-4B fine-tuning. The design is `Design Documents/DESIGN_indoor_navigation.md` (its editing
rules are at the top: only the user's own content). Choices it leaves open, and findings, are in
`docs/DECISIONS.md`. Paper notes: `research/paper-notes.md` (same editing rules).

The old tabletop repo `~/code/metric-spatial-grounding` is frozen. Do not edit it.

## Working with the user

- Don't assume; ask when a design or implementation choice is open.
- Commands that need sudo, logins or credentials: ask the user to run them, with the reason.

## Environment

- One conda env, `msg-nav` (Python 3.11, torch cu128, transformers 4.57.1), with this repo
  installed editable (`pip install -e . --no-deps`). `conda run -n msg-nav python ...`
- Never pipe a script into `conda run ... python -` (stdin is dropped). Write it to a file.
- Rendering is plain PyTorch on the GPU (`msg_data.interiorgs.render`, about 1.5 s per
  640x480 view). No compiled splatting library is installed (no CUDA toolkit / nvcc).

## Data

- InteriorGS: `~/datasets/interiorgs` (override with `INTERIORGS_ROOT`), 1,000 scenes, about
  55 GB. Download or resume: `conda run -n msg-nav python scripts/download_interiorgs.py`
  (paced for the Hub's 1,000 requests per 5 minutes; verifies sizes against
  `.manifest.json`). Gated: the user's Hugging Face login has accepted the terms.
- InteriorGS terms: non-commercial research only, no redistribution. Never commit renders or
  scene files; cite the dataset in publications.
- Molmo2-4B weights: HF cache, pinned revision in `src/msg_model/config.py`.
- Rendered datasets live on the Windows drive E: `/mnt/e/metric-spatial-grounding-for-navigation/runs/`
  (first dataset: `runs/v0`, made with `configs/data_v0.toml`; 14,399 views, 5.5 GB). Writing there is as
  fast as the Linux disk for rendering. `make_labels.py` keeps the slow part of each view's
  geometry in `<run>/cache/geometry` (reused while the settings and depth match; safe to delete).
- `data/`, `runs/` are git-ignored. The test fixture is `data/fixtures/interiorgs_tiny`, made by
  `conda run -n msg-nav python scripts/make_fixture.py` (needs scenes 0014_841007 and
  0015_840888 and a GPU).

## Commands

- Tests (CPU): `conda run -n msg-nav python -m pytest -q`
- GPU tests: `MSG_GPU_TESTS=1 conda run -n msg-nav python -m pytest -q tests/test_model_gpu.py -s`

## Layout

- `src/msg_data/`: on-disk format (`dataset.py`), config helpers (`config.py`), the Phase 1
  data config (`data_config.py`, defaults in `configs/data_v0.toml`), scene splits
  (`splits.py`, fixed in `configs/interiorgs_splits.json`), dataset-agnostic floor geometry
  (`geometry.py`), and later labels and evaluation.
- `src/msg_data/interiorgs/`: scene files and camera spots (`scene.py`), splat decoder
  (`splat.py`), renderer (`render.py`), view capture and camera sampling (`capture.py`),
  obstacle occupancy from the splats in 3D (`occupancy.py`, cached in `data/cache/occupancy`),
  per-view visible floor / obstacles / clearance (`view_geometry.py`).
- Phase 1 scripts: `render_views.py` (views for a split, resumable), `build_occupancy.py`,
  `validate_occupancy.py` (against InteriorGS's map), `inspect_geometry.py` (overlay sheets).
- Labels and evaluation: `src/msg_data/labels.py` (`scripts/make_labels.py`, `view_labels.py`),
  `src/msg_data/evaluate.py` (`scripts/evaluate.py`, `--oracle` scores the labels themselves).
  Phase 2 scripts: `run_zero_shot.py` (Molmo2-4B / ER, `bare` / `format` prompts, resumable),
  `results_table.py`. Results go to `<run>/eval/`.
- Cloud GPUs (AWS and Vast.ai, same jobs and S3 folders): `scripts/aws/launch.sh` /
  `scripts/vast/launch.sh` `zero-shot MODEL`, `train NAME ARM [overrides]`, `eval NAME ARM
  [--split S]` (a checkpoint's predictions, `scripts/predict.py`) or `sam3 SHARD NSHARDS` (AWS
  only); the job itself is `scripts/cloud/job.sh`, arguments and S3 layout in
  `scripts/cloud/common.sh`, versions in `requirements-cloud.txt` (`requirements-sam3.txt`). Details: `docs/DECISIONS.md`, Phase 0, "Cloud machines".
- `src/msg_model/`: Molmo2 formatting, XYZ branch, LoRA training and inference (seeded from
  the tabletop repo; `xyz_processor`, `geo_branch`, `build`, `loss`, `config` are verbatim).

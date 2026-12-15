# HamsterSense

Open-source research prototype for non-invasive video-based monitoring of pet hamster activity, pose and individual behavioural changes.

**Status:** pre-alpha (v0.1 work in progress); not a diagnostic tool. No clinical claims, automated pain scores or reassurance of health. Seek veterinary care for concerning symptoms regardless of software output.

## Goals
- Offline analysis of ordinary smartphone video, initially in Google Colab.
- Evaluate scientific pose estimation models on a dwarf hamster before interpreting derived measurements.
- Reproducible, quality-aware observations and eventually individual longitudinal baselines.
- No required paid AI API; no animal handling or induced stress for data collection.

Raw recordings, private annotations and model outputs must remain outside the public repository. Only synthetic or explicitly approved de-identified fixtures may be committed.

See `docs/` (specification, architecture, validation, roadmap, dependencies, pilot protocol).

## HS-001 (v0.1): pose-estimation proof of concept
Scope: read a clip, flag basic quality, run a pose adapter, export versioned CSV/JSON, an annotated video and review frames, and evaluate against manual annotations. Nothing is derived from the poses (no speed, activity, posture, gait, behaviour or health values).

### Install and test (CPU, no model)
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-ci.txt && pip install --no-deps -e .   # exact CI versions
python -m pytest -q
```
Only Python 3.13 with those pins has been tested.

### Commands
```bash
# Synthetic end-to-end run (replays a seeded known truth; NOT a model, NOT a measurement)
python -m hamstersense synthetic-demo --out /tmp/hs-demo

# Real zero-shot inference (optional stack; downloads weights; see licenses). Local clip, nothing is uploaded by this tool.
pip install -e ".[dlc]"                       # deeplabcut==3.0.3 (LGPL-3.0-or-later)
python -m hamstersense check-upstream          # verify the installed API
python -m hamstersense run --video clip.mp4 --out outputs/clip1 \
    --adapter dlc-superanimal-topviewmouse --camera-view top_down_fixed

# Manual annotation + evaluation (see docs/PILOT_PROTOCOL.md)
python -m hamstersense annotation-template --review-index outputs/clip1/review_frames/index.csv --session-id clip1 --split heldout --out ann.csv
python -m hamstersense evaluate --predictions outputs/clip1/pose.csv --mapping dlc-topviewmouse --out reports/pilot   # -> NOT_EVALUATED without annotations
```
Colab: `notebooks/01_pose_poc.ipynb` (private upload, setup, inference, download). **Real run: pending, not yet executed.**
Optional real-inference smoke test on your own clip (never in CI): `HAMSTERSENSE_SMOKE_VIDEO=clip.mp4 pytest -m real_inference -rs`.

### Outputs (schema_version 1.0)
`pose.csv` (one row per frame and native landmark: x_px, y_px, confidence, status, valid; null when missing; raw coordinates of low-confidence points are retained with `valid=false`), `quality_frames.csv`, `quality_summary.json`, `metadata.json` (hash, timing source, versions, model, config, limitations), `annotated.mp4`, `review_frames/`.

### Limitations
- Transfer of the mouse-trained SuperAnimal-TopViewMouse model to dwarf hamsters is **unvalidated**; the landmark mapping is unconfirmed. The evaluator reports NOT EVALUATED until real annotations exist. Thresholds are experimental.
- Implemented quality checks: blur and luminance (experimental thresholds). Camera movement, occlusion and out-of-frame are **unknown** (not implemented). View is user-declared, not inferred.
- Confidence is a raw model score, not a probability. Missing/occluded means unknown, never inactivity. No calibration: pixel units only.
- Timestamps come from the decoder; if unusable they fall back to frame index / nominal fps and are flagged. Rotated clips are refused by the DeepLabCut adapter.
- Model weights are licensed for academic, non-commercial use only and are never committed or redistributed. The project license is not yet selected. See `docs/DEPENDENCIES.md`.

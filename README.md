# HamsterSense

Open-source research prototype for non-invasive video-based monitoring of pet hamster activity, pose and individual behavioural changes.

**Status:** pre-alpha (v0.1 work in progress); not a diagnostic tool; **no scientific validation is claimed** (real inference and independent annotation results are pending). No clinical claims, automated pain scores or reassurance of health. Seek veterinary care for concerning symptoms regardless of software output.

## Product objective
HamsterSense is meant to help owners monitor the health, physical condition and behaviour of a pet hamster, notice potential anomalies early and get
actionable observations. The app opens on a **home dashboard**: the animal's profile and photograph, an overall traffic light, ten health areas, at most
three key observations with actions, a private diary (check-ins, weights, notes), a personal weight baseline and veterinary guidance with sources.

* Lights come from **what the owner reports**, using rules built from cited veterinary sources (not reviewed by a veterinarian). Automatic video
  indicators are unvalidated and stay **grey**; a model's confidence is never read as health. There is no health score and no diagnosis.
* The video pose analysis (DeepLabCut, SuperAnimal-TopViewMouse, trained on **laboratory mice**) is kept as an *experimental baseline* in the expert section.
  See `docs/MODEL_SURVEY.md` (hamster suitability, licences, alternatives) and `docs/HAMSTER_LANDMARKS.md` (proposed hamster landmark schema).
* Not verified: real iPhone use, real Google Drive, real model inference, veterinary review. See `docs/TESTING.md`.

## Goals
- Offline analysis of ordinary smartphone video, initially in Google Colab.
- Evaluate scientific pose estimation models on a dwarf hamster before interpreting derived measurements.
- Reproducible, quality-aware observations and eventually individual longitudinal baselines.
- No required paid AI API; no animal handling or induced stress for data collection.

Raw recordings, private annotations and model outputs must remain outside the public repository. Only synthetic or explicitly approved de-identified fixtures may be committed.

See `docs/` (specification, architecture, validation, roadmap, dependencies, pilot protocol).

## Quickstart: Google Colab (primary interface)
[Open in Colab](https://colab.research.google.com/github/solimena/hamster-sense/blob/feat/hs-001-pose-poc/notebooks/01_pose_poc.ipynb) (development branch) and press **▶** on the single cell. Answer how the video was filmed, confirm the upload and the model licence, choose a video: processing starts by itself and the results appear in the same place. No code, no shell commands, no settings (those are in a collapsed *Advanced* section).
Your video is processed in **Google's hosted Colab runtime**. Phone videos are turned upright and converted automatically, with the mapping back to your original file recorded. "Try a demo" runs everything on a synthetic clip with no upload and no model.
Finished analyses are saved in a private history (your own Google Drive, if you opt in, or the Colab session) and can be reopened, exported or deleted without re-running the model: `docs/HISTORY.md`.

Annotation and accuracy evaluation are a separate expert workflow (`notebooks/02_expert_annotation_validation.ipynb`). **The Colab workflow, GPU path and real model have not been run yet** (see `docs/COLAB.md`, `docs/TESTING.md`).

## Round 11: finding the animal first

Real tests showed the mouse pose model latching onto enclosure structures. HamsterSense now identifies and tracks the animal **before** any landmark or health analysis: automatic detection proposal or one-tap selection, SAM 2.1 / baseline tracking, explicit per-frame states (tracked, uncertain, occluded, out of frame, lost, absent), and a gate that blocks downstream analysis when identification is unreliable. The comparison of candidate detectors/trackers on real hamster recordings is **not yet run** and no production engine is selected: see `docs/VALIDATION.md` and `notebooks/03_detection_tracking_eval.ipynb`.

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
pip install -e ".[dlc]"                       # deeplabcut==3.0.3 (LGPL-3.0-or-later); the Colab app installs this itself, only when a new analysis starts
python -m hamstersense check-upstream          # verify the installed API
python -m hamstersense run --video clip.mp4 --out outputs/clip1 \
    --adapter dlc-superanimal-topviewmouse --camera-view top_down_fixed

# Declare a model-independent evaluation sample BEFORE inference, then annotate (see docs/PILOT_PROTOCOL.md)
python -m hamstersense sample-frames --video clip.mp4 --session-id clip1 --n 20 --seed 1 --out work/clip1/sample.json
python -m hamstersense annotation-template --metadata outputs/clip1/metadata.json --kind independent --sample work/clip1/sample.json --split heldout --out ann.csv
python -m hamstersense evaluate --predictions outputs/clip1/pose.csv --mapping dlc-topviewmouse --out reports/pilot   # -> NOT_EVALUATED without annotations
```
Colab: `notebooks/01_pose_poc.ipynb` (simple app, one hidden launch cell pinned to a reviewed commit) and `notebooks/02_expert_annotation_validation.ipynb` (expert workflow); see `docs/COLAB.md`. **Real run: pending, not yet executed.** Real inference through the CLI also needs `--weights-authorization academic-noncommercial|licensor-written-permission` (your recorded, unverified statement).
Dashboard/report extras: `pip install -e ".[notebook]"`.
Optional real-inference smoke test on your own clip (never in CI): `HAMSTERSENSE_SMOKE_VIDEO=clip.mp4 HAMSTERSENSE_SMOKE_CAMERA_VIEW=top_down_fixed pytest -m real_inference -rs -s` (counts detections; zero detections is a valid outcome).

### Outputs (schema_version 1.0)
`pose.csv` (one row per frame and native landmark: x_px, y_px, confidence, status, valid; null when missing; raw coordinates of low-confidence points are retained with `valid=false`), `quality_frames.csv`, `quality_summary.json`, `metadata.json` (hash, timing source, versions, model, config, limitations), `annotated.mp4`, `review_frames/`.

### Limitations
- Transfer of the mouse-trained SuperAnimal-TopViewMouse model to dwarf hamsters is **unvalidated**. Landmark definitions and the model-to-hamster mapping are **proposed and unconfirmed** (`docs/LANDMARKS.md`); the evaluator returns NOT_EVALUATED until real, independent annotations, a human-confirmed mapping and the sample minimums exist. Thresholds are experimental.
- Implemented quality checks: blur and luminance (experimental thresholds). Camera movement, occlusion and out-of-frame are **unknown** (not implemented). View is user-declared, not inferred.
- Confidence is a raw model score, not a probability. Missing/occluded means unknown, never inactivity. No calibration: pixel units only.
- Timestamps come from the decoder; if unusable they fall back to frame index / nominal fps and are flagged. Rotated clips are refused by the DeepLabCut adapter.
- The DeepLabCut API was inspected (signature, 3.0.3 source), not runtime-tested; the real model has not been run.

### Licensing (code and weights are separate)
- HamsterSense **source code** is licensed under **Apache-2.0** (`LICENSE`). This covers this repository's code only.
- Third-party **model weights are not part of this project and are not covered by that license.** The SuperAnimal-TopViewMouse weights are under a "Modified MIT" license per the [model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse): academic, non-commercial use only, no deliberate harm to animals. The card does not say whether private or hobby use qualifies; do not assume it, and ask the licensors if unsure. Weights are downloaded by you at run time and are never redistributed here. DeepLabCut is LGPL-3.0-or-later (optional extra). Details: `docs/DEPENDENCIES.md`. Not legal advice.

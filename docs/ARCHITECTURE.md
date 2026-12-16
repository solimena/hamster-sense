# Architecture (proposed)

Pipeline: VideoReader -> QualityAssessment -> PoseEstimator adapter -> PoseSequence -> Review/Validation -> ReportWriter. Later: calibrated motion/posture metrics -> behaviour segmentation -> baseline -> deviation reporting. Each stage consumes versioned records; no UI or model framework coupling in core.

Proposed layout:
- src/hamstersense/io: decoding and timestamps
- src/hamstersense/quality: camera/visibility checks
- src/hamstersense/pose: protocol, DeepLabCut adapter, synthetic adapter
- src/hamstersense/validation: manual reference and error metrics
- src/hamstersense/report: overlay and JSON/CSV exports
- notebooks/01_pose_poc.ipynb: Colab entry point
- tests/: fixtures generated locally, unit and integration tests

## Contracts
Session metadata: schema_version, session_id, source_sha256, camera_view, dimensions, timing_source, fps (nominal), calibration (optional), software/model versions, config, limitations. Pose row: session_id, frame_index, timestamp_s, landmark, x_px, y_px, confidence (nullable), visibility/status, model_id. Invalid or missing coordinates are null; raw predictions retained with validity flag. Never treat raw confidence as calibrated probability. Coordinate origin is top-left of orientation-corrected frame. Record transforms and do not silently resize coordinates. Per-frame quality flags include unknown/unchecked when not implemented, rather than fabricated pass.

## Design choices
Start with one DeepLabCut zero-shot candidate and a synthetic adapter; consider SLEAP/fine-tuning only after evaluating transfer. Separate optional ML dependencies from core. Use OpenCV/FFmpeg-compatible decoding with timestamp provenance, NumPy/SciPy for numerical operations, Pandas if useful. Keypoint-MoSeq is a later research candidate, not a classifier with preassigned behavioural labels.

Colab notebook clones the reviewed repository, sets up tested environment, accepts private video upload, runs inference, exports downloadable artifacts. Avoid uploading to external inference APIs. Local execution is preferred for privacy later. No hardware required initially.

## Round 10: layered product architecture

```
consumer app (app.py screens, consumer.py, home.py, home_css.py)           owner-facing: profile, home, check-in, diary, guidance, expert section
   |                         |
animal profile + history     health-observation domain (health/domains, rules)   lights from owner data only; automated -> GREY
(animals.py, history.py)         |
private persistence          veterinary knowledge (health/knowledge)             cited, NOT clinically reviewed, independent of any model
(session | Drive opt-in)
   |
computer vision / behavioural analysis (pose/*, pipeline, engine.py, engines.py)  replaceable engines; experimental baseline = mouse model
   |
scientific validation (validation/*, docs/VALIDATION.md)                          gates a domain leaving GREY
```

Rules enforced by tests: nothing under `health/` imports a pose/engine/pipeline/model module or reads a confidence value; `engines.py` lists no validated
domain; an automated observation can only be GREY; the consumer layer never writes outside `animals/` and `history/` (Drive: `MyDrive/HamsterSense/animals`
and `.../history`). Engines implement `pose.protocol`; adding a hamster-specific engine means a new adapter plus a registry entry and a validation record,
never a change to the rules. Third-party output during install, load and inference is redirected to `technical.log` (`techlog.quiet`), shown only in the
expert section. The landmark schema is in `HAMSTER_LANDMARKS.md`; model selection in `MODEL_SURVEY.md`.

## Round 11: detection-first layer

```
video -> VideoReader (original frames, orientation-corrected)
      -> tracking.pipeline.propose   (Detector.detect on a few frames; auto-select ONLY if exactly one plausible candidate is seen in >= 2 probe frames)
         or owner one-tap (numbered candidate / 3x3 grid cell)            -> Prompt(frame, box|point, source)
      -> VideoTracker.track          (SAM 2.1 / motion baseline / test oracle) -> Observation(mask, box, score?) per frame
      -> tracking.rules.classify     (documented rules; unvalidated product parameters in TrackingConfig) -> FrameTrack(state, reasons, ...)
      -> tracking.gate.evaluate_gate (>= 50 % tracked, >= 15 tracked frames, <= 30 % uncertain) -> reliable | IdentificationUnreliable
      -> only TRACKED frames: pose rows (status identity_not_established / outside_animal otherwise), motion descriptors, future indicators
```

Backends sit behind `tracking.backends.base.{Detector, VideoTracker}` and import their libraries lazily (`BackendUnavailable`, never a silent substitute). `tracking.registry` lists candidates with licences (read from model cards / READMEs, 2026-12-16) and whether their packages are importable. SAM 2.1 receives a **processing copy** (JPEG frames, longest side <= 640 px by default); masks are resized back to the original frame size and the transform is recorded. SAM 2 is installed from the official `facebookresearch/sam2` repository at a pinned commit (the `sam2` package on PyPI is a third-party repackaging and is not used). The tracking core does not import `health`, `pose` or any model library; `health` does not import `tracking`.

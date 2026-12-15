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

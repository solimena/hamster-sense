# Product requirements (v0.1 draft)

## Intended use
Research/personal observation of a pet dwarf hamster from ordinary RGB video, ultimately repeated non-invasive monitoring. Not a veterinary device or diagnostic test; never substitute for veterinary examination. Exact species and individual metadata are user-supplied, never inferred. No induced stress, restraint, wake-ups or deliberate illness experiments. Initial scope: single animal, uploaded clip, offline processing; top-down fixed camera is preferred. Handheld or multi-level cage footage is exploratory only.

## Functional requirements
| ID | Requirement | Release |
|---|---|---|
| FR-01 | Ingest MP4/MOV (supported decoder), report dimensions, duration, actual frame timestamps or explicitly flagged fallback, frame count, orientation and source hash. Reject corrupt/unsupported input clearly. | 0.1 |
| FR-02 | Flag camera movement, poor light, blur, occlusion, out-of-frame animal and unsupported view; allow manual view/ROI declaration and review. Never equate lost tracking with inactivity. | 0.1 |
| FR-03 | Evaluate DeepLabCut SuperAnimal-TopViewMouse zero-shot through a replaceable adapter; preserve native keypoints and confidence. Map only confirmed anatomical correspondences; tail points may be unsuitable for dwarf hamsters. | 0.1 |
| FR-04 | Export annotated video, per-frame keypoint CSV, metadata JSON, quality summary and manual review frames; preserve raw data separately from filtered values. | 0.1 |
| FR-05 | Compare predictions against manual annotations, report accuracy and coverage by keypoint and clip; reject unsupported measurements. | 0.1 |
| FR-06 | Estimate visible trajectory, speed, distance, activity fraction and posture proxies; physical units only with valid spatial calibration and camera geometry. | 0.2 |
| FR-07 | Evaluate gait and asymmetry only with sufficient visible limb landmarks, frame rate and appropriate view; report unavailable otherwise. | 0.2 |
| FR-08 | Identify candidate behavioural segments, then validate labels (exploration, grooming, eating, drinking, resting, wheel running) with human annotations. Do not infer sleep or consumption from proximity alone. | 0.3 |
| FR-09 | Explore respiration from stable resting side-view footage; output rate only after motion/artifact rejection and manual reference comparison. Tremor/morphology are experimental; no HR, temperature, weight or pain inference from RGB alone. | 0.4 |
| FR-10 | Learn within-individual baselines by time of day, recording setup and context; report persistent deviations with uncertainty and sufficient valid coverage. | 0.5 |
| FR-11 | Display annotated videos, observations, data quality, history and contextual deviations, never a composite health score. | 0.6 |
| FR-12 | Optional fixed camera monitoring, local processing, configurable retention and alerts for review, not diagnosis. | 1.0 |

## Non-functional requirements
- NFR-01: Python, notebook entry point in Colab, CPU-compatible core; GPU optional for inference; no paid API required.
- NFR-02: Record versions, model revision/hash when available, configuration, random seeds, input hash and processing timestamps; repeatable synthetic tests.
- NFR-03: Private local/user-controlled storage; exclude raw media, labels, model artifacts and secrets from Git; no telemetry.
- NFR-04: Explicit quality, missing values and evidence for all reported metrics; distinguish observation, anomaly and medical interpretation.
- NFR-05: Versioned interoperable CSV/JSON schema and modular interfaces; avoid framework coupling.
- NFR-06: Record dependency and weight licenses independently before redistribution; no redistribution of weights without permission.
- NFR-07: Humane passive collection and explicit limitations. No reassuring health status even if observations are unremarkable.

## Scope gates
v0.1 is an experiment, not a health monitor. A failed transfer from mice to hamsters is a valid result; do not lower thresholds silently. Later releases depend on validation, not dates.

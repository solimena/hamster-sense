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
| FR-11 | Display annotated videos, observations, data quality, history and contextual deviations. **Amended in Round 10:** a traffic-light summary per domain and overall is shown, but never a numeric or composite health score, and never a light derived from model confidence (see "Round 10 amendments"). | 0.6 |
| FR-12 | Optional fixed camera monitoring, local processing, configurable retention and alerts for review, not diagnosis. | 1.0 |

## Non-functional requirements
- NFR-01: Python, notebook entry point in Colab, CPU-compatible core; GPU optional for inference; no paid API required.
- NFR-02: Record versions, model revision/hash when available, configuration, random seeds, input hash and processing timestamps; repeatable synthetic tests.
- NFR-03: Private local/user-controlled storage; exclude raw media, labels, model artifacts and secrets from Git; no telemetry.
- NFR-04: Explicit quality, missing values and evidence for all reported metrics; distinguish observation, anomaly and medical interpretation.
- NFR-05: Versioned interoperable CSV/JSON schema and modular interfaces; avoid framework coupling.
- NFR-06: Record dependency and weight licenses independently before redistribution; no redistribution of weights without permission.
- NFR-07: Humane passive collection and explicit limitations. **Amended in Round 10:** automated observations never produce a reassuring status; GREEN exists only for what the *owner* reports and checked recently, is worded "no warning signs reported" (never "healthy" or "normal"), and is accompanied by its coverage and "not a medical assessment" (see "Round 10 amendments").

## Scope gates
v0.1 is an experiment, not a health monitor. A failed transfer from mice to hamsters is a valid result; do not lower thresholds silently. Later releases depend on validation, not dates.

## Round 10 amendments (product requirements restored)

Owner instruction (Round 10, 2026-12-16): the product objective has not changed. HamsterSense monitors the health, physical condition and behaviour of pet
hamsters, identifies potential anomalies and gives owners actionable observations. Usability, persistence, storage efficiency and scientific reliability
are supporting requirements. The video pose analysis (HS-001) is an expert/research feature, not the consumer experience.

### Why NFR-07 and FR-11 are amended, and what stays fixed
The original text forbade any reassuring status and any composite score. The Round 10 product requirement asks for an overall traffic light and one light
per health domain, including GREEN. The two are reconciled as follows (rationale for the review of PR #3):

* **No light is ever computed from a model, a model confidence or an unvalidated measurement.** Automated indicators are always GREY (`health/rules.py`).
* **GREEN comes only from the owner's own recent check** ("nothing noticed" in that area within 7 days; weight: at least 3 earlier weights and no drop).
  Wording: "No warning signs reported". The words "healthy" and "normal" and any number or score are not used.
* **The overall light is the worst light of the known domains** (RED > YELLOW > GREEN). GREEN overall also needs at least 5 domains with GREEN, otherwise
  GREY. The coverage ("based on N of 10 areas") is always shown. The values 7 days, 5 domains, 5 % and 10 % are **product parameters**, not clinical
  evidence, and need veterinary review.
* **Owner-reported warning signs are evaluated by rules from cited veterinary sources**, independent of any model (`health/knowledge.py`, `health/rules.py`).
  The knowledge base has **not** been reviewed by a veterinarian.
* Missing/occluded data remain unknown. No extrapolated metrics from unsupported views. No diagnosis, no pain score.

`CLAUDE.md` still lists "No clinical diagnosis, health score, pain score or healthy/normal claim". The implementation respects that text literally (no
score, no "healthy/normal"), but its spirit versus the new traffic lights needs the repository owner's confirmation or amendment; `CLAUDE.md` was not edited.

### Traffic-light semantics
GREEN: no anomaly observed within the scope of sufficiently reliable observations. YELLOW: credible observation requiring attention. RED: warning signs
requiring veterinary attention. GREY: insufficient, unavailable, unsupported or unvalidated information. Colour is never the only carrier: every light also
has a symbol and words, and its source is labelled (you reported / automatic, unvalidated / validated measurement).

### New functional requirements
| ID | Requirement | Status |
|---|---|---|
| FR-13 | Animal profile: name, species, sex, age (from birth date), weight; private persistence (session, or the owner's Google Drive after opt-in). | implemented |
| FR-14 | Consumer home dashboard understandable within ten seconds: profile and photograph, overall light with coverage, at most three key observations with actions, ten domain lights, collapsed detail. | implemented (not timed with real users) |
| FR-15 | Ten health domains: mobility/gait; posture/balance; respiratory; activity/rest; eyes, ears, face; coat/condition; feeding/hydration; weight; behaviour; elimination. | implemented as owner-reported rules; automated parts GREY |
| FR-16 | Manual diary: daily check-in (signs and "nothing noticed" per area), weights, free notes; delete per entry; delete an animal. | implemented |
| FR-17 | Individual weight baseline and trend (median of earlier weights in 60 days). | implemented (parameters unreviewed) |
| FR-18 | Veterinary guidance with sources, emergency wording, "not reviewed by a veterinarian" notice. | implemented (content not clinically reviewed) |
| FR-19 | Distinguish automated observations, owner-reported information and independently validated measurements. | implemented (no validated measurement exists) |
| FR-20 | Representative photograph of the actual animal, clean (no landmark labels or technical caption), automatically zoomed on the animal. | implemented (crop uses model landmarks for framing only) |
| FR-21 | Practical recording guidance. | implemented |
| FR-22 | Multiple replaceable analysis engines; health requirements drive model selection; mouse model is an experimental baseline. | registry implemented; no hamster-specific engine |
| FR-23 | Third-party library output kept out of the consumer interface, retained in a technical log shown in the expert section. | implemented |
| FR-24 | Metric denominators are explicit ("x of N landmark readings = frames x landmarks"; tail landmarks reported separately). | implemented |

### Acceptance criteria (Round 10)
1. CPU CI passes deterministic synthetic tests of the traffic-light semantics, model independence, profile/diary persistence, zoom, denominators and log capture. *(met locally and in CI at the pinned commit)*
2. A real iPhone user can create a profile, run a check-in, add a weight and read the dashboard in Colab. *(NOT yet verified: required before merge)*
3. A real hamster video analysed with the baseline gives a clean zoomed photograph and no lights changed by the video. *(NOT yet verified with a real model)*
4. A veterinarian reviews `health/knowledge.py` and the product parameters. *(NOT done)*
5. A hamster-specific engine is trained and independently validated per domain before any domain leaves GREY because of a video. *(NOT done; see `MODEL_SURVEY.md`)*

## Round 11 amendments: detection-first identification and tracking (P0)

Trigger: two real-video tests failed. The second, with an improved overhead camera, showed SuperAnimal-TopViewMouse landing on **enclosure structures** instead of the hamster. The product objective (health, physical condition and behaviour monitoring) is unchanged, but nothing anatomical or health-related may be derived from a frame in which the animal was not reliably identified.

| ID | Requirement | Status |
|---|---|---|
| FR-25 | Detection-first: identify the animal (open-vocabulary detector proposal, or one-tap selection) and segment/track it **before** any landmark or health analysis. | implemented (CPU-tested with synthetic scenes; real detectors and SAM 2.1 NOT run) |
| FR-26 | One-tap fallback when automatic detection fails or is ambiguous: numbered candidates, or a 3x3 grid of squares; the owner confirms the highlighted shape. | implemented (synthetic video and a real browser at 320/390/430 px) |
| FR-27 | Every frame has an explicit state: `tracked`, `uncertain`, `occluded`, `out_of_frame`, `lost`, `absent`, `not_selected`. Only `tracked` frames may feed downstream analysis; all others are **unknown, not inactivity**. | implemented |
| FR-28 | Reliability gate: analysis refuses to start (`IdentificationUnreliable`) without a sufficient animal track; pose rows outside the track or outside the animal mask are `identity_not_established` / `outside_animal`, raw values retained, never valid. | implemented |
| FR-29 | Provenance: original frames are never modified; boxes, centroids and masks are in original decoded-frame pixels; a resized processing copy is recorded in `backend.processing_transform`; masks are lossless RLE; key original frames are preserved as lossless PNG with SHA-256. | implemented |
| FR-30 | Movement descriptors (path length, fraction of moving steps, mask area) are derived from tracked frames only, in image pixels, unvalidated, with no physical units; they may later feed GREY automated observations. | implemented as library code (not surfaced to the owner) |
| FR-31 | A comparative evaluation (detection accuracy, mask IoU, tracking failures, false positives, inference time, GPU memory) on real recordings against independent annotations, with licence/dependency/T4 review, is required **before** any production engine is selected. | harness, annotation page and Colab notebook implemented; **evaluation NOT RUN** |
| FR-32 | SuperAnimal-TopViewMouse remains only an optional experimental baseline. | done |

Acceptance (Round 11): synthetic CPU tests (tests/test_tracking.py, tests/test_find_animal.py, tests/browser/test_find_browser.py) pass; the evaluation notebook runs on user-selected uploads and reports candidates that cannot load as NOT RUN. **Not accepted until:** the comparison is run on real hamster recordings with independent annotations (overhead and handheld, several coats and backgrounds, occlusion and absence, still and moving), on a free Colab T4. No production engine is selected before that.

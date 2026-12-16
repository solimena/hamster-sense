# Scientific evidence and validation protocol

## Evidence registry
- Ye et al. (2024), SuperAnimal pretrained pose estimation models for behavioral analysis, Nature Communications: https://doi.org/10.1038/s41467-024-48792-2 . Mouse top-view transfer is a candidate, not validated for dwarf hamsters. Official docs: https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html ; notebook: https://colab.research.google.com/github/DeepLabCut/DeepLabCut/blob/main/examples/COLAB/COLAB_YOURDATA_SuperAnimal.ipynb .
- Weinreb et al. (2024), Keypoint-MoSeq: parsing behavior by linking point tracking to pose dynamics, Nature Methods: https://doi.org/10.1038/s41592-024-02318-2 . Unsupervised pose segments require behavioural interpretation and validation; later scope.
- Edmunson et al. (2021), Indicators of Postoperative Pain in Syrian Hamsters: https://pubmed.ncbi.nlm.nih.gov/33500019/ . Tested indicators had limited sensitivity; Syrian hamsters and postoperative context differ from dwarf pet hamsters. Do not implement clinical pain inference from these results.
- OpenCV https://opencv.org/ ; SciPy https://scipy.org/ ; scikit-learn https://scikit-learn.org/ ; SLEAP https://sleap.ai/ (alternative, not initial dependency). Check package and checkpoint licenses separately.

## HS-001 evaluation
Collect voluntary fixed overhead clips (prefer 1080p, 30–60 fps, diffuse light, familiar environment), plus a handheld clip as a negative/robustness example. No animal manipulation or waking. Record setup, lighting, time and visibility; never commit private footage. A single clip is only a feasibility smoke test. Initial pilot target: at least 3 clips across sessions and 60 manually annotated frames, with visible snout, left/right ears and torso landmarks where anatomically defensible. Use consistent manual definitions; mark occluded/not applicable, not guessed. Separate tuning and held-out clips; ideally independent second annotator for a subset. **Frame selection (synchronized with docs/PILOT_PROTOCOL.md):** the frames counted towards the 60 are a *predeclared, model-independent sample* (about 20 per clip: one random frame per equal segment, seeded, drawn from the frame count only, declared before inference and exported as raw frames), annotated without seeing any model output. Difficult frames (rapid motion, low light, occlusion, selected by looking at model output or by eye) are reviewed *additionally* as a separate `model_informed` set, reported apart and never part of the gate. Rationale: choosing frames with knowledge of model output biases the accuracy estimate; the earlier wording ("spanning motion, rest and difficult frames") cannot be made model-independent. Coverage of motion and rest is not stratified in v0.1 and is a known limitation of a uniform sample.

Report per-landmark median/90th percentile pixel error and normalized error (body length from reliable manual anchors, denominator recorded), fraction of visible ground-truth points predicted within chosen threshold, accepted prediction coverage, missingness, and false positives on occluded/absent frames. Report confidence threshold sweep and per-clip results; include uncertainty and examples of failures. Proposed exploratory gate (not clinical or literature-derived): on held-out supported-view clips, at least 80% coverage of visible core landmarks and median normalized error <= 0.10 body lengths for each core landmark, with high-error tails and occlusion failures explicitly reviewed; revise thresholds transparently before further testing if definitions need change. No gait/respiration/health gate implied. If annotations or footage are insufficient, status NOT EVALUATED; if thresholds fail, document and evaluate adaptation before downstream metrics. Do not tune against held-out frames.

## Later validation
Motion metrics: synthetic known paths, calibrated fixed camera, comparison with manually tracked trajectories. Behaviour: held-out video segments, per-class precision/recall and unknown class. Respiration: independently manually counted visible breathing cycles in resting clips, error and rejected-window rate; no forced respiratory tests. Baseline: initial 7–14 days only if coverage adequate, stratify by circadian period and setup, distinguish absence/occlusion from rest, test false alerts on normal held-out sessions. No claim of clinical sensitivity/specificity without independent veterinary validation.

## Round 10: validation status per health domain

| Domain | Owner-reported rules (veterinary sources, unreviewed) | Automated indicator | Validated measurement |
|---|---|---|---|
| Mobility and gait | yes | none (GREY) | none |
| Posture and balance | yes | none (GREY) | none |
| Respiratory patterns | yes | none (GREY) | none |
| Activity and resting patterns | yes | none (GREY) | none |
| Eyes, ears, face | yes | none (GREY) | none |
| Coat and condition | yes | none (GREY) | none |
| Feeding and hydration | yes | none (GREY) | none |
| Weight evolution | owner weights vs personal baseline (parameters unreviewed) | none (GREY) | none |
| Behavioural changes | yes | none (GREY) | none |
| Elimination habits | yes | none (GREY) | none |

Entry criteria for removing GREY from an automated indicator: (1) a hamster-specific model with a documented licence; (2) annotated held-out animals and
independent annotation; (3) per-measurement error against a reference; (4) a written limitation of the camera view; (5) review of the user-facing wording.
No such evidence exists today. The mouse baseline has not been validated on hamsters.

Veterinary knowledge base: sources and retrieval date are in `health/knowledge.py` (MSD/Merck Veterinary Manual pet-owner pages, Chewy education pages
written with exotic-vet input, Wood Green). Urgency classes (RED/YELLOW) are a product decision from that wording. **Not reviewed by a veterinarian.**

## Round 11: identification and tracking evaluation protocol

**Status: NOT RUN.** No real hamster recording and no independent annotation exist in the development environment, so no detector, SAM 2.1 or tracker result has been measured. No production engine is selected.

Required before selection (`notebooks/03_detection_tracking_eval.ipynb`, `src/hamstersense/evaluation`):
- Recordings: overhead and handheld; several animals and coat colours; complex enclosure backgrounds; occlusion and animal absence; stationary and moving animals. Free Colab T4 runtime.
- Reference: independent box annotations on ~30 sampled frames per video, made with `annotate_boxes.html` (never shows model output); present / absent / hidden flags; optional masks.
- Metrics (fixed definitions, not tuned): precision/recall at box IoU >= 0.5 where *predicted present = state tracked*; false-positive rate on absent frames; mean mask IoU (against the annotated mask, otherwise the annotated box, reported as such); wrong-object frames (tracked box IoU < 0.1 with the annotated animal); lost events; seconds per frame; GPU peak allocated memory (`torch.cuda.max_memory_allocated`, n/a without CUDA); model identifier and revision; package versions.
- Two modes per candidate: `auto` (detector proposal; ambiguous = needs selection) and `tap` (the first annotated box as the prompt, an upper bound for the one-tap fallback).
- Candidates that cannot load are reported NOT RUN with the reason.
- Licence, dependency and Colab T4 feasibility are recorded per candidate; T4 feasibility is "not verified" until measured.

Synthetic tests only prove that the harness, states, gate and provenance behave as specified. They say nothing about any real model.

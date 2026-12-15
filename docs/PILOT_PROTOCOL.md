# HS-001 pilot protocol (operational companion to docs/VALIDATION.md)

Thresholds are experimental engineering gates, not clinical or literature-derived. A single clip is a feasibility smoke
test only. Nothing here handles, wakes or stresses the animal. **No scientific validation is claimed** until real inference and
independent annotation results exist and have been reviewed by people.

## Evaluation integrity rules (enforced by `hamstersense evaluate`)
- Annotations are bound to a clip by `source_sha256`. A clip (hash) belongs to one session and one split; tuning and held-out
  must be **disjoint by hash**; duplicate clips, duplicate keys, non-finite or out-of-frame values and malformed files are rejected, not repaired.
- A **tuning** set is required. The acceptance confidence threshold is chosen on tuning clips only (the report gives a 0.0-0.9 sweep per clip/split) and passed
  explicitly; it is never tuned on held-out frames.
- **Independent sample:** the primary statistics and the gate use a *predeclared, model-independent* frame sample (`sample-frames`: one random frame per equal segment,
  seeded, drawn from the frame count only, **before** inference). Every declared frame must be annotated for all core landmarks (dropping hard frames would bias the estimate).
  The evaluator checks the sample belongs to the clip, covers the annotated independent frames, and predates the run's start time (self-reported timestamps).
- **Difficult-frame review** (frames picked using model output, `review_frames/`) is annotated as `model_informed`, reported in a separate table, and never gated.
  Rationale for departing from the "spanning motion, rest and difficult frames" wording of VALIDATION.md: model-selected frames bias estimates, so the
  headline numbers come from the independent sample and difficult frames are an additional, separately reported review.
- Absent predictions count as failures among eligible reference points. A missing body-length denominator stays unknown (never imputed); eligible counts are reported.
  Too few held-out reference points or too few valid denominators give NOT_EVALUATED, not FAIL.
- Minimums (experimental, not statistically derived): >= 3 clips and >= 60 independent frames in total, >= 1 tuning and >= 1 held-out clip, >= 15 visible held-out
  reference points and >= 15 (and >= 50%) normalization-eligible points per core landmark.
- Provenance guards: `--data-origin real` must be given explicitly, predictions must come from a scientific model (not the synthetic replay), the landmark mapping must carry a
  human sign-off (docs/LANDMARKS.md), and an accept threshold must be given. Otherwise the status is NOT_EVALUATED (a `gate_dry_run_NOT_A_RESULT` may be shown only for logic checks).
- Statuses: `NOT_EVALUATED`, `GATE_MET`, `GATE_NOT_MET`. Even `GATE_MET` states that scientific validation is not claimed (no second-annotator agreement, no confidence intervals).
  Gate values use unrounded statistics.

## Steps
The notebook (`docs/COLAB.md`) performs steps 2-3 and the raw-frame export for you and provides an offline annotation tool for step 4; the commands below are the equivalent CLI route.
1. **Record** voluntary fixed overhead clips (see VALIDATION.md); keep a private note of setup, lighting, time, visibility. Upload nothing outside your own runtime; never commit footage.
2. **Declare the independent sample first:** `python -m hamstersense sample-frames --video clip.mp4 --session-id clip1 --n 20 --seed <seed> --out work/clip1/sample.json`
3. **Run inference** with the same session id and a declared camera view:
   `python -m hamstersense run --video clip.mp4 --out work/clip1/run --session-id clip1 --adapter dlc-superanimal-topviewmouse --camera-view top_down_fixed`
   (or `notebooks/01_pose_poc.ipynb`). Pass `--independent-sample work/clip1/sample.json` so the sample frames are excluded from the model-informed review frames and the predicted keypoints are hidden on them in `annotated.mp4`; export their raw PNGs with the notebook (or `hamstersense.annotate.frames.export_independent_frames`). Outputs: `pose.csv`, `quality_frames.csv`, `quality_summary.json` (includes the detection counts), `metadata.json`, `annotated.mp4`, `review_frames/`.
   Record the real-run outcome, including zero detections, by hand.
4. **Annotate** (raw frames; definitions in docs/LANDMARKS.md; use a pseudonymous annotator id):
   `python -m hamstersense annotation-template --metadata work/clip1/run/metadata.json --kind independent --sample work/clip1/sample.json --split tuning|heldout --out ann_clip1.csv`
   and optionally `--kind model_informed --review-index work/clip1/run/review_frames/index.csv` for difficult-frame review. `status` is `visible` (give x_px,y_px),
   `occluded` or `not_applicable` (no coordinates, never guess). Pilot target: >= 3 clips, >= 60 independent frames, a held-out subset never used for tuning, ideally a second annotator
   (run a separate evaluation per annotator; agreement is not computed in v0.1). Concatenate files with a single header row.
5. **Choose the acceptance threshold on tuning clips only.**
6. **Evaluate:** `python -m hamstersense evaluate --predictions work/*/run/pose.csv --samples work/*/sample.json --annotations ann_all.csv --mapping mapping.json --data-origin real --accept-threshold <t> --out reports/pilot`
   (`metadata.json` must sit beside each `pose.csv`). Per-landmark median/p90 pixel and normalized error, coverage, missingness, norm-eligible counts, false positives on occluded/not-applicable points,
   per-clip and per-split tables, input hashes of every file.
7. A `GATE_NOT_MET` is a valid result: document it and evaluate adaptation before any downstream metrics.

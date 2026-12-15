# HS-001 pilot protocol (operational companion to docs/VALIDATION.md)

Thresholds are experimental engineering gates, not clinical or literature-derived. A single clip is a feasibility
smoke test only. Nothing here handles, wakes or stresses the animal.

1. **Record** voluntary fixed overhead clips (see VALIDATION.md). Keep a private note of setup, lighting, time, visibility.
   Upload nothing outside your own runtime; never commit footage.
2. **Run** `python -m hamstersense run --video clip.mp4 --out outputs/clip1 --adapter dlc-superanimal-topviewmouse --camera-view top_down_fixed`
   (or use `notebooks/01_pose_poc.ipynb`). Outputs: `pose.csv`, `quality_frames.csv`, `quality_summary.json`,
   `metadata.json`, `annotated.mp4`, `review_frames/` (raw and overlay PNGs, `index.csv`).
3. **Annotate**: `python -m hamstersense annotation-template --review-index outputs/clip1/review_frames/index.csv --session-id <id> --split tuning|heldout --out ann_clip1.csv`.
   Review frames are chosen from the model output (low coverage, high/low pixel displacement, evenly spaced); they are
   input to *manual* annotation, not labels. Annotate the **raw** PNGs.
   - Landmarks: `snout`, `left_ear`, `right_ear`, `torso_center` (core) and `tail_base` (only the body-length anchor with `snout`).
     left/right are the animal's. Write down your exact definitions once and use them for every clip.
   - `status`: `visible` (give x_px,y_px, origin top-left, pixels of the raw PNG), `occluded` or `not_applicable` (leave coordinates empty; never guess).
   - Pilot target: >= 3 clips across sessions, >= 60 reviewed frames (about 20 per clip), a held-out subset (`split=heldout`) never used for tuning; ideally a second annotator on a subset.
   - Concatenate the per-clip CSVs (single header row) into one annotation file.
4. **Choose the acceptance confidence threshold on `tuning` clips only** (the evaluation JSON includes a 0.0-0.9 sweep per group and per clip).
5. **Evaluate**: `python -m hamstersense evaluate --predictions outputs/*/pose.csv --annotations ann_all.csv --mapping dlc-topviewmouse --accept-threshold <t> --out reports/pilot`.
   The report lists per-landmark median/p90 pixel and normalized error (denominator: per-frame manual snout->tail_base distance, recorded; unknown if either is not visible), coverage, missingness, false positives on occluded/not-applicable points, per-clip and per-split tables. The proposed gate (>= 80% coverage of visible core landmarks and median normalized error <= 0.10 body lengths on held-out clips) is only evaluated when a threshold is given, a held-out split exists, and the pilot target is met; otherwise the status is **NOT_EVALUATED** with reasons.
6. The `dlc-topviewmouse` landmark mapping (`snout->nose`, `torso_center->mouse_center`, ears->ears, `tail_base->tail_base`) is **proposed and unconfirmed**; a human must confirm anatomical correspondence for the dwarf hamster before drawing conclusions. A FAIL is a valid result: document it and evaluate adaptation before any downstream metrics.

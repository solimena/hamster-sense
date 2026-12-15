# Using HamsterSense in Google Colab (primary interface, v0.1)

Research prototype, **not a diagnostic tool**. No health, pain, activity or behaviour interpretation. Missing or occluded points are unknown,
not inactivity. **No scientific validation is claimed.**

**Status of this workflow:** the notebook and its helper code are tested with synthetic data (CI, CPU) and a *dry execution*
(no Colab, no GPU, no model, Colab upload stubbed; see `docs/TESTING.md`). **It has not been run in Colab, on a GPU, or with the real model.**
The first real run is yours to do and to record.

[Open in Colab](https://colab.research.google.com/github/solimena/hamster-sense/blob/feat/hs-001-pose-poc/notebooks/01_pose_poc.ipynb)
(development branch; after merge use the pinned link below).

## What you do (no code, no shell)
1. Open the notebook. **Runtime > Change runtime type > T4 GPU** (the real model is slow on CPU).
2. Fill in the form in cell 1:
   - **Demo mode**: runs everything on a built-in synthetic clip with a synthetic stand-in model. No upload, no weights. It tests the software, not an animal.
   - **Camera view**: you declare it (never inferred). Only `top_down_fixed` produces valid keypoints; other views keep raw values marked not valid.
   - **Session ID**: letters, digits, `. _ -`; no personal data.
   - **Weights authorization** and the **hosted processing** checkbox (both required for the real model; see below).
   - Pipeline threshold, the dashboard's starting view threshold, number of independent frames, optional report/ZIP choices.
3. **Runtime > Run all.** When the upload cell asks, pick one `.mp4`/`.mov` file (upright, no rotation metadata).
4. Read the dashboard (cell 6). Download the annotation tool (cell 7) if you want to measure accuracy. Report and ZIP downloads come from cell 9.

Any failure stops the notebook with a plain-language message and leaves no stale results (outputs of an earlier run are deleted before a new one starts).

## Where your video is processed
The upload goes to **your Colab runtime, a virtual machine hosted by Google**. Your video is processed on Google's infrastructure under your Google account
and Colab's terms. HamsterSense sends nothing to any other inference service; the real model downloads its weights from Hugging Face inside that runtime.
Only upload videos you are allowed to process this way. Do not commit videos, annotations, reports or ZIP files to a repository.

## Model-weights license (separate from the Apache-2.0 code)
The SuperAnimal-TopViewMouse weights use a "Modified MIT" license (academic, non-commercial, no deliberate harm to animals; see `docs/DEPENDENCIES.md`).
The model card does **not** say whether private or hobby use qualifies, so this project does not assume it. Before any real inference you choose a basis in the form
(`academic-noncommercial` or `licensor-written-permission`); the default `none selected` blocks real inference. The choice is **your statement**: it is recorded in
`provenance_notebook.json` and the report, and it is **not verified** by the software.

## What the dashboard shows
Three things that must not be confused:
1. **Model confidence**: the model's raw score per point and frame (not a probability, not accuracy).
2. **Detection coverage**: share of frames with an accepted keypoint (confidence >= the pipeline threshold). Not accuracy.
3. **Independently measured anatomical accuracy**: only from your manual annotations of the independent sample, via the evaluator. Shown as **NOT_EVALUATED** until then.

The slider in the dashboard (**visualization threshold**) only changes what is drawn. It never changes predictions, the exported files, the pipeline acceptance threshold
or the separate **evaluation threshold** (cell 8), and never any evaluation result. Also shown: video metadata and processing summary, detection outcome
(including zero detections), per-landmark coverage, observation status counts (accepted / low confidence / unsupported view / invalid / missing / no detection / not processed),
measured frame-quality statistics with the **unknown** checks listed explicitly (camera movement, occlusion, out-of-frame are not implemented), model-informed review frames
(raw and annotated), and the scientific status with limitations. Playback uses H.264 copies (re-encoded to at most 960 px wide) made with ffmpeg; the original file is untouched.

## Independent annotation
Before inference the notebook declares a model-independent sample of frames (from the frame count only) and exports every sampled frame as a **raw PNG**
with the source SHA-256 and frame index (`independent_frames/`, `manifest.json`). `annotation_tool.html` is a single offline file: open it in your browser, read the landmark
definitions, click each landmark or mark it *occluded* / *not applicable*, and export a CSV in the existing annotation schema (`sample_kind=independent`).
- The tool and the exported frames contain **no model output**. In `annotated.mp4` the predicted keypoints are **hidden** on the independent frames, and the independent frames are excluded from the model-informed review frames, so you can annotate without having seen the predictions. (An expert can reveal them with `--reveal-independent-overlays` only after annotating.)
- Landmark definitions in the tool mirror `docs/LANDMARKS.md`, which is **proposed, not confirmed**. The software never confirms a mapping; the evaluator requires a human-signed mapping JSON.
- Cell 8 (optional) evaluates your CSV: upload the CSV and the confirmed mapping JSON. One clip never reaches a gate (>= 3 clips and >= 60 independent frames are required); the result then stays `NOT_EVALUATED`.
- Annotate model-informed review frames separately (`model_informed`); they are reported apart and never gated.

## Report and ZIP
- **HTML report**: one self-contained file (inline plotly.js, no external requests, no original video). Contains measurements, coverage, quality statistics, charts (with a display-only threshold slider), status and limitations. Review-frame images are embedded only if ticked.
- **ZIP**: provenance, analysis artifacts (`pose.csv`, `quality_*`, `metadata.json`, `annotated.mp4`, review frames), report, independent frames + manifest + annotation tool, and a `MANIFEST.json` with SHA-256 of every file. The original video is **excluded** unless ticked.

## Reproducibility, provenance and pinning
The setup cell clones the repository at `REPO_REF`, prints the commit, and aborts if `EXPECTED_COMMIT` is set and differs. Provenance (commit, ref, Python, platform, package versions,
GPU, ffmpeg, all form settings, weights authorization statement) is written to `provenance_notebook.json` in the run folder and into the report and ZIP.
The weights revision is not exposed by DeepLabCut: note the download date manually (`docs/DEPENDENCIES.md`).

**Pinning a release after merge** (maintainers/users):
1. Merge, then tag a release, e.g. `git tag v0.1.0 && git push origin v0.1.0`; copy the full commit SHA (`git rev-parse v0.1.0^{commit}`).
2. In cell 1 set `REPO_REF = "refs/tags/v0.1.0"` and `EXPECTED_COMMIT = "<full sha>"` (change the defaults in the notebook in a follow-up commit).
3. Replace the badge/link branch in the README and this file with the tag: `https://colab.research.google.com/github/solimena/hamster-sense/blob/v0.1.0/notebooks/01_pose_poc.ipynb`.
During development the default ref is the reviewed pull-request ref `refs/pull/3/head`, with `EXPECTED_COMMIT` empty (the run is then marked "not pinned").

## Troubleshooting
- *"Tick ... hosted Colab runtime"* / *"Choose a weights authorization"*: required for real inference; use demo mode to explore.
- *No GPU detected*: Runtime > Change runtime type > T4 GPU, then Run all again.
- *Colab asks for a restart after install*: restart the runtime and use Run all again.
- *The video could not be used*: upload one upright `.mp4`/`.mov`; re-export phone videos that carry rotation metadata.
- *Playback unavailable*: ffmpeg/libx264 missing; analysis files are still valid and downloadable.

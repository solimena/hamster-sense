# What is tested, and what is not (HS-001, Colab-first interface)

Three different levels. Passing a lower level never implies the higher one.

| Level | What it is | Where | Status |
|---|---|---|---|
| 1. Synthetic integration tests | Deterministic, runtime-generated synthetic clips and a synthetic stand-in adapter; CPU only; no network, GPU, model or user recordings. Covers pipeline, exports, evaluator integrity, independent frame export, annotation CSV compatibility (the tool's JavaScript is run under Node), dashboard data/figures, HTML report, ZIP bundle, Colab helper functions, H.264 transcoding (ffmpeg) | `pytest` locally and in CI | see PR for actual results |
| 2. Notebook dry execution | The single launch cell of `notebooks/01_pose_poc.ipynb` is executed in-process (`tests/test_notebook.py`) with git/pip faked, then the app is driven programmatically (`tests/test_app.py`: consent gating, upload via the widget's value, progress, errors, results, optional exports) with a pixel-based stand-in model or the synthetic adapter; the expert notebook's cells are dry-executed in `tests/test_expert_notebook.py` with `google.colab` stubbed | `pytest` | see PR |
| 3. Actual Colab / GPU / real model | The notebook in Google Colab with the real SuperAnimal-TopViewMouse model on a real clip, plus human review of outputs | `tests/test_real_inference_smoke.py` (opt-in) and a manual Colab run | **NOT RUN.** No claim is made that the Colab workflow, the GPU path, the model download or the real model work |

**Real-browser UI tests (`tests/browser`).** The real `App` runs in a real kernel behind a Voila server and headless Chrome (phone viewport, touch, `prefers-color-scheme` light/dark plus Voila's dark theme) renders and operates it: no horizontal overflow, no truncated labels, stacked full-width controls and >= 44 px targets at 320/375/390/430 px; computed text/background contrast (>= 4.5, >= 3 for disabled) for the initial, selected, focused, filled, results and error states; the file chooser, immediate status, progress, results, visible errors and the native-uploader success/failure/cancel paths. CI sets `HAMSTERSENSE_REQUIRE_BROWSER=1`, so a missing Chrome fails there instead of skipping. **These are not iOS Safari tests**: WebKit/Safari is not available in the sandbox or CI, Voila's widget manager is not Colab's, and no real touch keyboard or large upload is exercised.

**Resilience and honest-presentation tests.** `tests/test_resilience.py` injects failures after a successful (stand-in) inference (dashboard drawing, reading for display, report, ZIP creation, over-large page parts) and asserts that the run folder is byte-identical, a ZIP exists and the download button is visible, that the ZIP was written before drawing started, and that redrawing does not re-run inference; a failing inference still removes the unfinished run. `tests/test_exploratory_view.py` pins the four-measure separation, `valid=false` for unsupported views, the raw/threshold/eligibility numbers, the best frame (never from the independent sample), exploratory overlay colours, timings/hardware/log capture and stream restoration. The browser suite also simulates a dashboard failure in a real browser and the Redraw button. The 137 MB figure for embedded review frames was measured on a synthetic 389-frame 720x1280 run (stand-in model, not the user's data).

Phone-video handling (rotation 90/180/270, AVI/MKV/WebM conversion, coordinate mapping back to the original file) is tested with generated clips and needs `ffmpeg`/`ffprobe`.

Not tested at all: how the app looks and behaves in a real browser or in Colab (widget styling, `FileUpload` with large files, `files.download`), the install of DeepLabCut in Colab (possible dependency conflicts), rendering of the dashboard/report/annotation tool in a real browser (only the JavaScript logic under Node and the HTML text are checked), ipywidgets 7 (Colab's default; CI uses 8.1.9),
playback of the H.264 files in a browser (codec, pixel format and fast-start layout are checked with ffprobe), and accuracy of any model on hamsters.

CI requirements: Python 3.13 with the pins in `requirements-ci.txt`, `ffmpeg` (with libx264) and `node`. Tests that need ffmpeg or node are **skipped with a reason** when missing; a skip is reported as "not tested", not as a pass.

Reproduce:
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements-ci.txt && pip install --no-deps -e .
python -m pytest -q -rs          # -rs lists skips and their reasons
```
Real-inference smoke test (yours, optional; never in CI): see README.

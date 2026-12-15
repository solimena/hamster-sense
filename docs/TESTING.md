# What is tested, and what is not (HS-001, Colab-first interface)

Three different levels. Passing a lower level never implies the higher one.

| Level | What it is | Where | Status |
|---|---|---|---|
| 1. Synthetic integration tests | Deterministic, runtime-generated synthetic clips and a synthetic stand-in adapter; CPU only; no network, GPU, model or user recordings. Covers pipeline, exports, evaluator integrity, independent frame export, annotation CSV compatibility (the tool's JavaScript is run under Node), dashboard data/figures, HTML report, ZIP bundle, Colab helper functions, H.264 transcoding (ffmpeg) | `pytest` locally and in CI | see PR for actual results |
| 2. Notebook dry execution | The single launch cell of `notebooks/01_pose_poc.ipynb` is executed in-process (`tests/test_notebook.py`) with git/pip faked, then the app is driven programmatically (`tests/test_app.py`: consent gating, upload via the widget's value, progress, errors, results, optional exports) with a pixel-based stand-in model or the synthetic adapter; the expert notebook's cells are dry-executed in `tests/test_expert_notebook.py` with `google.colab` stubbed | `pytest` | see PR |
| 3. Actual Colab / GPU / real model | The notebook in Google Colab with the real SuperAnimal-TopViewMouse model on a real clip, plus human review of outputs | `tests/test_real_inference_smoke.py` (opt-in) and a manual Colab run | **NOT RUN.** No claim is made that the Colab workflow, the GPU path, the model download or the real model work |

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

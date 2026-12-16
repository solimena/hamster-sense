# Dependencies, upstream verification and licenses (HS-001)

## Upstream API verification (DeepLabCut)
Verified **2026-12-15** by reading the source of the `deeplabcut==3.0.3` wheel from PyPI (latest release then).
The package was **not imported or executed** (heavy torch stack; Hugging Face blocked in the dev sandbox).
`hamstersense check-upstream` re-checks the *installed* package against the same expectations at run time; it is a **signature inspection only** (`runtime_tested: false`), not a test of inference.

| Item | Verified value (3.0.3) |
|---|---|
| Entry point | `deeplabcut.video_inference_superanimal(videos, superanimal_name, model_name, detector_name=None, ..., dest_folder=None, ..., video_adapt=False, ..., max_individuals=10, ..., device="auto", ..., create_labeled_video=True)` |
| Model | `superanimal_name="superanimal_topviewmouse"`, `model_name="hrnet_w32"` (top-down, PyTorch) |
| Detector | required for `hrnet_w32`; documented value `fasterrcnn_resnet50_fpn_v2` (the only one listed) |
| Return | `{video_path: DataFrame}`; columns MultiIndex `(scorer, individuals, bodyparts, coords)`, coords `x, y, likelihood`; also written to `<dest>/<stem>_<scorer>.h5` |
| No detections | raises `RuntimeError("No pose predictions were made ...")` if nothing is detected in the whole video |
| Native keypoints | 27 (`nose`, `left_ear`, `right_ear`, ..., `mouse_center`, `tail_base`, ..., `head_midpoint`) |
| Weights | downloaded at first use from Hugging Face by `dlclibrary` |

Unverified assumptions (to confirm in the first real run): how missing keypoints appear (NaN vs. negative sentinel; both
are treated as missing), and whether DeepLabCut's decoder applies video rotation metadata (rotated clips are refused by the adapter).

## Tested versions
| Context | Python | numpy | opencv-python-headless | pytest | pandas | deeplabcut | Result |
|---|---|---|---|---|---|---|---|
| CI / dev sandbox (CPU, no model) | 3.13 | 2.5.3 | 5.0.0.93 | 9.1.1 | 3.0.5 | not installed | see PR (package API inspected only; plotly 7.2.0, ipywidgets 8.1.9, ipython 9.19.1) |
| Colab + GPU, real inference | – | – | – | – | – | 3.0.3 (target) | **PENDING, not run** (the notebook prints and saves the real versions) |

plotly, ipywidgets and ipython are pinned in `requirements-ci.txt` (plotly==7.2.0, ipywidgets==8.1.9, ipython==9.19.1) only so the CI can test the dashboard on CPU; the same tests also use `ffmpeg` and `node` from the CI image. pandas is used only by the result-format fixture test. `deeplabcut 3.0.3` itself requires `pandas<3`; the CI pin does
not install it. Record the real Colab environment here after the first run.

## Licenses (code and model weights are separate; not legal advice)
| Component | License | Notes |
|---|---|---|
| HamsterSense source code (this repository) | **Apache-2.0** (`LICENSE`, `pyproject.toml`) | applies to the code in this repository **only**; chosen by the project owner |
| SuperAnimal-TopViewMouse **weights** | **"Modified MIT"** per the [model card](https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse) (copy retrieved 2026-12-14) | **not** covered by Apache-2.0; academic, non-commercial use only; must not be used to deliberately harm animals; commercial use needs a separate license from the licensors. The card does not say whether private or hobby use counts as academic/non-commercial, so it must not be assumed: ask the licensors (contact on the card) if unsure. Never committed, vendored or redistributed here; the user downloads them at run time |
| deeplabcut 3.0.3 | LGPL-3.0-or-later (package metadata) | optional extra, imported at run time, not vendored |
| plotly 7.2.0 | MIT (package metadata) | optional `notebook` extra (dashboard, report); its JavaScript bundle is inlined into the HTML report |
| voila 0.5.13 (BSD), ipykernel 7.4.0 (BSD-3-Clause), playwright 1.66.0 (Apache-2.0) | see PyPI metadata | test-only (`requirements-ci.txt`): real-browser UI tests drive the system Chrome; nothing is installed for users |
| ipywidgets 8.1.9, ipython 9.19.1 | BSD-3-Clause (package metadata) | optional `notebook` extra (dashboard widgets); preinstalled in Colab |
| ffmpeg + ffprobe (system binaries, libx264) | LGPL/GPL depending on build | not a Python dependency and not vendored; used to make browser-playable H.264 copies and to turn uploaded phone videos upright / convert them to MP4 (rotation read with ffprobe). libx264 is GPL: the binary comes from your system/Colab. If it is missing, playback is skipped and the analysis is unaffected |
| numpy, opencv-python-headless, pytest, pandas | check each package's own metadata | not vendored |

Keeping the layers apart: the Apache-2.0 grant does not extend to weights, datasets, DeepLabCut or any output derived from a model;
users are responsible for the terms of every component they install or download. Do not add weights, model outputs or user footage to the repository
(`.gitignore` and a CI test enforce this for common file types).

Model revision: the upstream API does not expose the Hugging Face file revision, and the model card lists none.
Exports record `revision: "unrecorded"`; note the download date and file hashes manually.

## Weights authorization (Colab and CLI)
Real inference is refused unless the user supplies `--weights-authorization academic-noncommercial|licensor-written-permission` (CLI) or chooses it in the notebook form. This is a recorded, **unverified** user statement; the software does not decide whether a use is permitted, and private or hobby use is not assumed to be permitted.

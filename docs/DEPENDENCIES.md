# Dependencies, upstream verification and licenses (HS-001)

## Upstream API verification (DeepLabCut)
Verified **2026-12-15** by reading the source of the `deeplabcut==3.0.3` wheel from PyPI (latest release then).
The package was **not imported or executed** (heavy torch stack; Hugging Face blocked in the dev sandbox).
`hamstersense check-upstream` re-checks the *installed* package against the same expectations at run time.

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
| CI / dev sandbox (CPU, no model) | 3.13 | 2.5.3 | 5.0.0.93 | 9.1.1 | 3.0.5 | not installed | see PR |
| Colab + GPU, real inference | – | – | – | – | – | 3.0.3 (target) | **PENDING, not run** |

pandas is used only by the result-format fixture test. `deeplabcut 3.0.3` itself requires `pandas<3`; the CI pin does
not install it. Record the real Colab environment here after the first run.

## Licenses (flag before any redistribution; not legal advice)
| Component | License | Note |
|---|---|---|
| hamstersense (this repo) | **not yet selected** | no `LICENSE` file; `pyproject.toml` declares none |
| deeplabcut 3.0.3 | LGPL-3.0-or-later (package metadata) | optional extra, not vendored |
| SuperAnimal-TopViewMouse weights | "Modified MIT" per the Hugging Face model card (2026-12-14 copy): academic, non-commercial use only; no deliberate harm to animals; commercial use needs a separate license | never committed or redistributed; downloaded by the user |
| numpy, opencv-python-headless, pytest, pandas | check each package's own metadata before redistribution | |

Model revision: the upstream API does not expose the Hugging Face file revision, and the model card lists none.
Exports record `revision: "unrecorded"`; note the download date and file hashes manually.

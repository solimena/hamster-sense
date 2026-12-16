# Model survey: what can serve hamster health monitoring?

Status: written 2026-12-16 for Round 10 of PR #3. It is a **limited web survey** (a handful of searches and page fetches, listed in "Sources"), not a systematic
review. Statements marked *(not verified)* are taken from general knowledge or from a snippet and must be checked before they drive a decision. Nothing here
is a measurement made by HamsterSense, and no model below has been run on hamster video by this project.

## Why this survey exists

The current engine, DeepLabCut `superanimal_topviewmouse` (HRNet-w32, 27 landmarks, 7 of them tail), was trained on **laboratory mice** (the model-zoo page
describes it as trained on over 5K mice from lab videos, with a known C57 bias). A pet hamster is a different species with a different body plan: a stocky
body, a vestigial tail, cheek pouches and a different coat. Renaming or hiding the mouse landmarks would not change what the network learned, so this project
does **not** do that. The mouse model is kept only as an **experimental baseline** (`engines.py`, role `experimental_baseline`). The health-monitoring
requirements decide which model is selected, not the reverse.

## Findings

| Candidate | What it is | Hamster evidence found | Licence (as found) | Camera view | Notes |
|---|---|---|---|---|---|
| **Hamster-specific pretrained pose model or keypoint dataset** | none found | **None found** in this survey (three searches). Absence of evidence in a limited search, not proof of absence. | n/a | n/a | One 2015 arXiv paper on depth-camera mouse pose estimation also shows hamster results (depth + colour pairs). No public model or dataset was identified from it *(not verified)*. |
| **SuperAnimal-TopViewMouse** (DeepLabCut Model Zoo) | pretrained, 27 keypoints incl. 7 tail | Mice only. Not hamster. | weights: "Modified MIT", academic non-commercial, see `pose/dlc.py` `LICENSE_NOTE` | top-down, fixed camera | current baseline; zero-shot output on a hamster is unvalidated |
| **SuperAnimal-Quadruped** (DeepLabCut Model Zoo) | pretrained on "Quadruped-40K/80K", 39 keypoints (model-zoo page); HRNet-w32 + Faster R-CNN detector for DLC 3 | The training description lists mice, rats, horses, dogs, cats, elephants and others; **no hamster is named** in the pages read. The model card says it is intended for **side-view** quadruped images. | Model-card metadata read: `apache-2.0` with an extra "may not be used to harm any animal" sentence and a pointer to EPFL-TTO for commercial licences. Revisions differ; **verify at the pinned revision**. | side view | would need a different recording protocol than the current top-down one |
| **AP-10K + MMPose / RTMPose** | 10,015 images, 23 families, 54 species, 17 quadruped keypoints (COCO style); MMPose is the training toolbox; RTMPose-m AP-10K ONNX models exist via `rtmlib` | The pages read do not list species; whether hamsters appear is **not verified**. | dataset: CC-BY-4.0 (repo licence section); MMPose: Apache-2.0; rtmlib/RTMPose weights: *(not verified)* | mixed, wild/zoo photographs | 17 generic keypoints are too coarse for cheek pouch, ears or eyes |
| **iRodent** (Adaptive Motor Control Lab) | 443 iNaturalist images of rodents (suborder Myomorpha) with keypoints and masks, COCO format | Myomorpha includes hamsters taxonomically; whether the 443 images contain hamsters is **not verified** | Apache-2.0 (record page) | wild photographs | too small to train on; useful as an extra source of rodent appearance |
| **Custom DeepLabCut 3 model (transfer learning)** | fine-tune from a SuperAnimal or ImageNet backbone on annotated hamster frames | needs **our own annotated hamster data** | DeepLabCut: LGPL-3.0; weights inherit the licence of the starting checkpoint | any (chosen by the protocol) | the lab states that tens to a couple of hundred labelled frames are typical for DLC projects *(snippet, not verified for hamsters)* |
| **Custom SLEAP model** | top-down or bottom-up, GUI for labelling | needs our own annotated data | older releases state "Clear BSD, intended for research/academic use only" (PyPI 1.1.4); **current licence not verified** | any | strong labelling workflow; licence must be checked |
| **Lightning Pose** | semi-supervised pose package | needs own data | *(not verified)* | any | reported to reduce labels needed; not evaluated here |
| **SAM 2 (Meta)** | promptable segmentation and tracking in video | class-agnostic; no species training needed, but not validated on hamsters | code and weights Apache-2.0; SA-V dataset CC BY 4.0 | any | can supply a mask and a tight crop (body size, coat region) rather than landmarks; heavier (GPU) |
| **Ultralytics YOLO** (detector/pose) | fast detectors | none specific | **AGPL-3.0 or paid enterprise licence**; applies to trained models too | any | copyleft conflicts with a permissive distribution model; not selected by default |
| **Complementary appearance/behaviour models** (eyes, ears, coat, posture classification) | image classifiers or unsupervised behaviour segmentation (e.g. Keypoint-MoSeq, already in `VALIDATION.md`) | no hamster-specific health-appearance model was found | varies | varies | a classifier would need labelled hamster images with veterinary-confirmed ground truth |

## Decision criteria (driven by the ten health domains)

1. **Species suitability**: evidence on hamsters, or a plan to create it (annotated hamster frames, held-out animals).
2. **Landmarks that serve the domains**: eyes, ears, cheek pouches, back line, flanks, paws (see `HAMSTER_LANDMARKS.md`). Generic 17-point quadruped
   skeletons and mouse skeletons with tails do not carry facial or pouch information.
3. **Camera-view restrictions**: top-down fixed (home enclosure/play box) versus side view. Unsupported views produce unknown, not extrapolated metrics.
4. **Licence**: code and weights are assessed separately; copyleft or non-commercial terms are recorded; no assumption that private use is permitted.
5. **Speed and resources**: Colab GPU is the primary runtime; CPU is slow and requires a confirmation.
6. **Validation evidence**: a health domain may only stop being grey when independent validation exists for that exact measurement (`VALIDATION.md`).

## Recommendation

* Keep `superanimal_topviewmouse_hrnet_w32` as the **experimental baseline** and label it as a mouse model everywhere.
* The primary path to a hamster-suitable engine is **custom transfer learning with hamster data** (DeepLabCut 3 or SLEAP, selected after a licence check),
  using the proposed schema in `HAMSTER_LANDMARKS.md`, owner-consented recordings, held-out animals and independent annotation.
* Use **SAM 2** (Apache-2.0) as a candidate for animal detection/segmentation to crop and frame the animal, evaluated separately and never as health evidence.
* Treat **SuperAnimal-Quadruped** as a possible initialisation checkpoint only after its licence at the pinned revision is confirmed and if a side-view
  protocol is acceptable.
* Do not adopt Ultralytics YOLO by default (AGPL-3.0).
* No engine is validated for any health domain. Until that changes, every automated indicator stays **grey** (`health/rules.py`, `engines.py`).

## Not done / open

No model was run on hamster video. No hamster annotations exist. Licences marked *(not verified)* were not read from primary sources. A systematic search
(Google Scholar, dataset registries, MMPose and DeepLabCut model zoos) is still to be done by a person.

## Sources (retrieved 2026-12-16)

* DeepLabCut Model Zoo: https://deeplabcut.github.io/DeepLabCut/docs/ModelZoo.html and https://www.mackenziemathislab.org/dlc-modelzoo
* SuperAnimal-Quadruped model card (Hugging Face): https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-Quadruped
* Ye et al., SuperAnimal pretrained pose estimation models for behavioral analysis, Nature Communications 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC11192880
* AP-10K (NeurIPS 2021) repository and paper: https://github.com/superz678/ap-10k , https://arxiv.org/abs/2108.12617
* MMPose (Apache-2.0) and rtmlib animal models: https://mmpose.readthedocs.io/ , https://github.com/Tau-J/rtmlib
* iRodent dataset: https://doi.org/10.5281/zenodo.8250392
* SLEAP: https://pypi.org/project/sleap/ (release 1.1.4 licence statement) and https://github.com/talmolab/sleap
* Lightning Pose: https://pmc.ncbi.nlm.nih.gov/articles/PMC10168383
* SAM 2: https://ai.meta.com/blog/segment-anything-2/ and https://github.com/facebookresearch/sam2
* Ultralytics licensing: https://www.ultralytics.com/licensing
* Mouse pose estimation from depth images (includes hamster results): https://arxiv.org/pdf/1511.07611

## Round 11: detection and segmentation candidates (retrieved 2026-12-16)

| Candidate | Licence as found | Notes |
|---|---|---|
| SAM 2.1 (facebookresearch/sam2) | code and checkpoints Apache-2.0 (README); Python >= 3.10, torch >= 2.5.1, torchvision >= 0.20.1; checkpoints tiny 38.9M, small 46M, base+ 80.8M, large 224.4M parameters | README gives speeds on A100 and no VRAM figures: **T4 memory not verified**. Video API read from the repository at commit 2b90b9f (`from_pretrained`, `init_state(offload_video_to_cpu, offload_state_to_cpu)`, `add_new_points_or_box`, `propagate_in_video`). Install from the official repository: the PyPI `sam2` package is a third-party repackaging. |
| OWLv2 (`google/owlv2-base-patch16-ensemble`) | model card Apache-2.0, 0.2B parameters | Open-vocabulary, text query "hamster". NOT tested on hamsters. |
| Grounding DINO (`IDEA-Research/grounding-dino-base`) | model card Apache-2.0, 0.2B parameters | Text-grounded detector. NOT tested on hamsters. |
| YOLO-World | repository README states GPL-3.0 (some hosted metadata says Apache-2.0: conflict; treated as GPL) | Not integrated. |
| Ultralytics YOLO | AGPL-3.0 or enterprise licence | Not integrated. |
| Florence-2 | not researched | Not evaluated. |
| OpenCV MOG2 | OpenCV Apache-2.0 | Classical baseline; follows moving objects only. |

No candidate has been run on a hamster recording or on a Colab T4. Selection requires the evaluation in docs/VALIDATION.md.

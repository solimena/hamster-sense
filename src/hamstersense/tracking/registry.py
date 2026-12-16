"""Candidate registry for the comparison: what each candidate is, its licence as found, and whether it can run here. Availability = the packages are
importable (checked with find_spec, nothing is imported or downloaded). 'Tested on a free Colab T4' is recorded ONLY from real evaluation runs."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass

LICENCE_CHECKED = "2026-12-16"


@dataclass(frozen=True)
class Candidate:
    id: str
    label: str
    detector: str | None  # backend key
    tracker: str | None
    licence: str  # code / weights as found; '(not verified)' where not read from a primary source
    requires: tuple[str, ...]  # importable modules
    notes: str
    default_for_production: bool = False  # NO candidate is selected until a real evaluation exists


CANDIDATES: tuple[Candidate, ...] = (
    Candidate("motion_mog2", "Background subtraction (OpenCV MOG2) - classical baseline", "motion_mog2", "motion_mog2", "OpenCV Apache-2.0", ("cv2",),
              "CPU only. Moving objects only; a stationary animal disappears. Lower bound for the comparison."),
    Candidate("owlv2+sam2.1", "OWLv2 detection + SAM 2.1 tracking", "owlv2", "sam2", "OWLv2 model card Apache-2.0; SAM 2.1 Apache-2.0 (README)",
              ("transformers", "torch", "sam2"), "Text query 'hamster' proposes boxes; the chosen box prompts SAM 2.1. T4 feasibility and memory: NOT measured."),
    Candidate("groundingdino+sam2.1", "Grounding DINO detection + SAM 2.1 tracking", "grounding_dino", "sam2", "Grounding DINO base model card Apache-2.0; SAM 2.1 Apache-2.0",
              ("transformers", "torch", "sam2"), "Heavier text-grounded detector. T4 feasibility and memory: NOT measured."),
    Candidate("tap+sam2.1", "One-tap selection + SAM 2.1 tracking (no detector)", None, "sam2", "SAM 2.1 Apache-2.0", ("torch", "sam2"),
              "The owner taps the animal (or a grid cell); no automatic detection needed. The fallback when detection fails."),
    Candidate("yolo_world", "YOLO-World (not integrated)", None, None, "GPL-3.0 per the repository README (a fork's README says so; verify upstream)", (),
              "Not integrated: copyleft licence. Listed for completeness."),
    Candidate("ultralytics_yolo", "Ultralytics YOLO (not integrated)", None, None, "AGPL-3.0 or enterprise licence", (),
              "Not integrated: copyleft licence."),
    Candidate("superanimal_topviewmouse", "SuperAnimal-TopViewMouse pose (experimental baseline, not a detector)", None, None,
              "weights: see pose/dlc.py LICENSE_NOTE", ("deeplabcut",),
              "Pose model trained on laboratory mice; real tests picked enclosure structures. Optional experimental baseline only."),
)

BY_ID = {c.id: c for c in CANDIDATES}


def available(c: Candidate) -> tuple[bool, list[str]]:
    if c.id in ("yolo_world", "ultralytics_yolo", "superanimal_topviewmouse"):
        return False, ["not an integrated tracking candidate"]
    missing = []
    for m in c.requires:
        try:
            found = importlib.util.find_spec(m) is not None
        except Exception:  # noqa: BLE001 - a guarded or broken import system means 'not available', never a crash
            found = False
        if not found:
            missing.append(m)
    return not missing, missing


def make_backends(candidate_id: str, device: str | None = None, sam_size: str = "tiny"):
    """(detector or None, tracker) for a candidate. Raises BackendUnavailable (never substitutes another backend)."""
    from .backends.base import BackendUnavailable
    c = BY_ID[candidate_id]
    ok, missing = available(c)
    if not ok:
        raise BackendUnavailable(f"{c.label}: missing packages {missing}")
    det = trk = None
    if c.detector == "owlv2":
        from .backends.owlv2 import Owlv2Detector
        det = Owlv2Detector(device=device)
    elif c.detector == "grounding_dino":
        from .backends.grounding_dino import GroundingDinoDetector
        det = GroundingDinoDetector(device=device)
    elif c.detector == "motion_mog2":
        from .backends.motion_baseline import MotionBaseline
        det = trk = MotionBaseline()
    if c.tracker == "sam2":
        from .backends.sam2 import Sam2Tracker
        trk = Sam2Tracker(size=sam_size, device=device)
    if trk is None:
        raise BackendUnavailable(f"{c.label} is not an integrated tracker")
    return det, trk

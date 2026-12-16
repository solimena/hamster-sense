"""Data types of the tracking layer. Coordinates are ALWAYS pixels of the decoded, orientation-corrected original frame (top-left origin).
A backend that works on a resized copy must map its output back and say so in ``BackendInfo.processing_transform``."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

SCHEMA = "hamstersense.tracking/1"
COORDINATE_SYSTEM = "original decoded frame pixels, top-left origin, x right, y down"


class TrackState(str, Enum):
    TRACKED = "tracked"  # one plausible animal mask/box, consistent with the previous frames
    UNCERTAIN = "uncertain"  # something was found but identity is doubtful (low score, implausible size/jump)
    OCCLUDED = "occluded"  # was inside the frame, now (almost) hidden; expected to return
    OUT_OF_FRAME = "out_of_frame"  # leaving or outside the image border
    LOST = "lost"  # not found for longer than allowed after being tracked: identity must be re-established
    ABSENT = "absent"  # no animal found and none was being followed
    NOT_SELECTED = "not_selected"  # no identification was made for this segment (needs detection or a tap)


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 in original pixels
    score: float  # the detector's raw score; NOT a probability and never read as health
    label: str = ""

    @property
    def area(self) -> float:
        return max(0.0, self.box[2] - self.box[0]) * max(0.0, self.box[3] - self.box[1])


@dataclass(frozen=True)
class Prompt:
    """How the animal was identified: a box from a detector, or the owner's tap (a point, or a box around a tapped cell)."""
    frame_index: int
    box: tuple[float, float, float, float] | None = None
    point: tuple[float, float] | None = None
    source: str = "detector"  # detector | user_tap | user_cell | test


@dataclass
class Observation:
    """What a backend reports for one frame. ``mask`` is a bool array of the ORIGINAL frame size (or None)."""
    frame_index: int
    mask: np.ndarray | None = None
    box: tuple[float, float, float, float] | None = None
    score: float | None = None  # backend's raw score, if any


@dataclass(frozen=True)
class TrackingConfig:
    """Product parameters of the state rules. They are NOT validated; they decide when downstream analysis is refused."""
    min_score: float = 0.3  # below: UNCERTAIN (a raw detector/segmenter score, used only as a gate, never as a health value)
    border_margin_frac: float = 0.01  # a mask/box within this fraction of the frame border counts as touching it
    min_area_frac: float = 0.0005  # smaller than this fraction of the frame: not an animal (UNCERTAIN)
    max_area_frac: float = 0.5  # larger: likely an enclosure structure or the whole floor (UNCERTAIN)
    occlusion_area_ratio: float = 0.35  # mask area below this fraction of the recent median area: OCCLUDED
    growth_area_ratio: float = 2.5  # mask area above this multiple of the recent median area: UNCERTAIN (possible drift onto a structure)
    max_jump_body_lengths: float = 3.0  # centroid jump per frame above this many body lengths: UNCERTAIN
    lost_after_frames: int = 30  # OCCLUDED/ABSENT-after-tracked for longer than this: LOST
    recent_window: int = 15


@dataclass
class FrameTrack:
    frame_index: int
    timestamp_s: float
    state: TrackState
    reasons: list[str] = field(default_factory=list)
    box: tuple[float, float, float, float] | None = None
    centroid: tuple[float, float] | None = None
    area_px: int | None = None
    score: float | None = None
    mask_rle: dict | None = None  # {"size": [h, w], "counts": [...]} row-major, alternating 0/1 runs starting with 0

    def to_dict(self) -> dict:
        return {"frame_index": self.frame_index, "timestamp_s": self.timestamp_s, "state": self.state.value, "reasons": list(self.reasons),
                "box": None if self.box is None else [round(v, 2) for v in self.box],
                "centroid": None if self.centroid is None else [round(v, 2) for v in self.centroid],
                "area_px": self.area_px, "score": self.score, "mask_rle": self.mask_rle}


@dataclass
class TrackResult:
    frames: list[FrameTrack]
    prompts: list[Prompt]
    provenance: dict
    backend: dict
    config: TrackingConfig
    timings: dict = field(default_factory=dict)
    needs_selection: bool = False
    candidates: list[Detection] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def states(self) -> list[TrackState]:
        return [f.state for f in self.frames]

    def tracked_indices(self) -> set[int]:
        return {f.frame_index for f in self.frames if f.state == TrackState.TRACKED}

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for f in self.frames:
            out[f.state.value] = out.get(f.state.value, 0) + 1
        return out

    def to_dict(self, include_masks: bool = True) -> dict:
        d = {"schema": SCHEMA, "coordinate_system": COORDINATE_SYSTEM, "provenance": self.provenance, "backend": self.backend,
             "config": self.config.__dict__, "prompts": [p.__dict__ for p in self.prompts], "timings": self.timings,
             "needs_selection": self.needs_selection, "notes": self.notes,
             "candidates": [{"box": c.box, "score": c.score, "label": c.label} for c in self.candidates],
             "counts": self.counts(), "frames": [f.to_dict() for f in self.frames]}
        if not include_masks:
            for f in d["frames"]:
                f["mask_rle"] = None
        return d


def mask_to_rle(mask: np.ndarray) -> dict:
    """Lossless row-major run-length encoding of a bool mask in original frame coordinates."""
    flat = np.asarray(mask, dtype=bool).ravel()
    if flat.size == 0:
        return {"size": list(mask.shape), "counts": []}
    change = np.flatnonzero(np.diff(flat.astype(np.int8))) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0]:
        runs = [0] + runs
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": [int(r) for r in runs]}


def mask_from_rle(rle: dict) -> np.ndarray:
    h, w = rle["size"]
    out = np.zeros(h * w, dtype=bool)
    pos, val = 0, False
    for r in rle["counts"]:
        if val:
            out[pos:pos + r] = True
        pos += r
        val = not val
    return out.reshape(h, w)

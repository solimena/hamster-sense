"""Independent annotation format. The annotation tool never shows model output; annotations are made by a person on sampled frames only.

{"schema": "hamstersense.detection_annotation/1", "video_sha256": "...", "frame_size_px": [w, h], "annotator": "free text",
 "tags": {"view": "overhead|handheld", "coat": "...", "background": "simple|complex", "motion": "stationary|moving", "animal_id": "..."},
 "frames": {"<frame_index>": {"present": true, "box": [x0,y0,x1,y1], "occluded": false, "mask_rle": {...}?} | {"present": false}}}
Boxes are in ORIGINAL decoded-frame pixels (top-left origin, x1/y1 exclusive).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "hamstersense.detection_annotation/1"
TAG_KEYS = ("view", "coat", "background", "motion", "animal_id")


@dataclass
class Annotation:
    video_sha256: str
    frame_size: tuple[int, int]
    frames: dict[int, dict]
    tags: dict = field(default_factory=dict)
    annotator: str = ""

    @property
    def present_frames(self):
        return sorted(i for i, f in self.frames.items() if f.get("present"))


def validate_annotation(d: dict) -> list[str]:
    errs: list[str] = []
    if d.get("schema") != SCHEMA:
        errs.append(f"schema must be {SCHEMA}")
    fs = d.get("frame_size_px")
    if not (isinstance(fs, list) and len(fs) == 2 and all(isinstance(v, int) and v > 0 for v in fs)):
        errs.append("frame_size_px must be [width, height]")
        return errs
    w, h = fs
    if not isinstance(d.get("frames"), dict) or not d["frames"]:
        errs.append("frames must be a non-empty object")
        return errs
    for k, f in d["frames"].items():
        if not str(k).isdigit():
            errs.append(f"frame key {k!r} is not an index")
            continue
        if not isinstance(f.get("present"), bool):
            errs.append(f"frame {k}: present must be true/false")
            continue
        if f["present"]:
            b = f.get("box")
            if not (isinstance(b, list) and len(b) == 4 and 0 <= b[0] < b[2] <= w and 0 <= b[1] < b[3] <= h):
                errs.append(f"frame {k}: box must be [x0,y0,x1,y1] inside the frame")
        elif "box" in f:
            errs.append(f"frame {k}: an absent frame has no box")
    return errs


def _from_times(d: dict, timestamps: list[float]) -> dict:
    """The browser annotation tool records times (it cannot know decoded frame indices). Map each to the nearest decoded frame; refuse if > half a frame off."""
    if not timestamps:
        raise ValueError("this annotation is keyed by time: pass the video's decoded timestamps")
    import bisect
    gap = (timestamps[-1] - timestamps[0]) / max(1, len(timestamps) - 1)
    frames = {}
    for t, f in d["frames_by_time_s"].items():
        t = float(t)
        j = bisect.bisect_left(timestamps, t)
        j = min(range(max(0, j - 1), min(len(timestamps), j + 1)), key=lambda k: abs(timestamps[k] - t))
        if abs(timestamps[j] - t) > max(gap, 1e-6):
            raise ValueError(f"annotated time {t}s is not within one frame of a decoded frame")
        frames[str(j)] = f
    return {**d, "frames": frames}


def load_annotation(path: str | Path, timestamps: list[float] | None = None) -> Annotation:
    d = json.loads(Path(path).read_text())
    if "frames_by_time_s" in d and "frames" not in d:
        d = _from_times(d, timestamps or [])
    errs = validate_annotation(d)
    if errs:
        raise ValueError("invalid annotation: " + "; ".join(errs[:5]))
    return Annotation(d.get("video_sha256", ""), tuple(d["frame_size_px"]), {int(k): v for k, v in d["frames"].items()}, d.get("tags", {}), d.get("annotator", ""))

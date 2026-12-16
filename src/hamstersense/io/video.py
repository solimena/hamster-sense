"""Video decoding with explicit timestamp provenance (FR-01)."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = (".mp4", ".mov")

TIMING_DECODER_PTS = "opencv_pos_msec"
TIMING_FALLBACK = "nominal_fps_fallback"


class VideoError(Exception):
    """Raised for missing, unsupported, corrupt or empty input."""


@dataclass(frozen=True)
class Frame:
    index: int
    timestamp_s: float
    image: np.ndarray  # BGR, orientation-corrected


@dataclass
class VideoInfo:
    width: int
    height: int
    fps_nominal: float | None
    frame_count_declared: int | None
    frame_count_decoded: int
    duration_s: float | None
    timing_source: str
    timestamps_s: list[float] = field(repr=False)
    orientation_meta_deg: int | None
    orientation_auto_applied: bool
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "width_px": self.width,
            "height_px": self.height,
            "fps_nominal": self.fps_nominal,
            "frame_count_declared": self.frame_count_declared,
            "frame_count_decoded": self.frame_count_decoded,
            "duration_s": self.duration_s,
            "timing_source": self.timing_source,
            "orientation_meta_deg": self.orientation_meta_deg,
            "orientation_auto_applied": self.orientation_auto_applied,
            "coordinate_origin": "top-left of orientation-corrected frame",
            "resize_transform": "none (coordinates are in decoded-frame pixels)",
            "warnings": list(self.warnings),
        }


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    try:
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    except Exception:  # property unsupported by backend
        pass
    return cap


def _timestamps_or_fallback(raw_ms: list[float], fps: float | None) -> tuple[list[float], str, list[str]]:
    """Use decoder timestamps if strictly increasing and finite; else nominal-fps fallback, flagged."""
    warnings: list[str] = []
    ts = [m / 1000.0 for m in raw_ms]
    ok = len(ts) > 0 and all(math.isfinite(t) for t in ts)
    if ok and len(ts) > 1:
        ok = all(b > a for a, b in zip(ts, ts[1:]))
    if ok:
        return ts, TIMING_DECODER_PTS, warnings
    if fps is None or not math.isfinite(fps) or fps <= 0:
        raise VideoError("decoder provided no usable timestamps and no valid nominal fps")
    warnings.append(
        "decoder timestamps unavailable or non-monotonic; timestamps derived from frame_index/nominal fps "
        "(timing_source=nominal_fps_fallback) and may not reflect true capture times (e.g. variable frame rate)"
    )
    return [i / fps for i in range(len(raw_ms))], TIMING_FALLBACK, warnings


class VideoReader:
    """Validates a clip on construction and streams orientation-corrected frames."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.is_file():
            raise VideoError(f"video file not found: {self.path.name}")
        if self.path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise VideoError(
                f"unsupported container '{self.path.suffix}'; supported: {', '.join(SUPPORTED_EXTENSIONS)}"
            )
        if self.path.stat().st_size == 0:
            raise VideoError("video file is empty")
        self.sha256 = sha256_file(self.path)
        self.info = self._scan()

    def _scan(self) -> VideoInfo:
        cap = _open_capture(self.path)
        if not cap.isOpened():
            cap.release()
            raise VideoError("could not open video (corrupt or unsupported codec)")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            fps = float(fps) if fps and math.isfinite(fps) and fps > 0 else None
            declared = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            declared = declared if declared > 0 else None
            orient = cap.get(cv2.CAP_PROP_ORIENTATION_META)
            orient_deg = int(orient) if orient is not None and math.isfinite(orient) else None
            raw_ms: list[float] = []
            shape = None
            while True:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                if shape is None:
                    shape = img.shape
                elif img.shape != shape:
                    raise VideoError("frame size changes mid-video; not supported")
                raw_ms.append(float(cap.get(cv2.CAP_PROP_POS_MSEC)))
        finally:
            cap.release()
        if shape is None:
            raise VideoError("no decodable frames (corrupt or unsupported video)")
        ts, source, warns = _timestamps_or_fallback(raw_ms, fps)
        if declared is not None and declared != len(raw_ms):
            warns.append(f"declared frame count {declared} != decoded {len(raw_ms)} (possibly truncated file)")
        if len(ts) > 1:
            step = (ts[-1] - ts[0]) / (len(ts) - 1)
            dur = ts[-1] + step
        else:
            dur = None  # single frame: duration unknown
        return VideoInfo(
            width=int(shape[1]),
            height=int(shape[0]),
            fps_nominal=fps,
            frame_count_declared=declared,
            frame_count_decoded=len(raw_ms),
            duration_s=dur,
            timing_source=source,
            timestamps_s=ts,
            orientation_meta_deg=orient_deg,
            orientation_auto_applied=True,
            warnings=warns,
        )

    def frames(self) -> Iterator[Frame]:
        cap = _open_capture(self.path)
        try:
            i = 0
            while i < self.info.frame_count_decoded:
                ok, img = cap.read()
                if not ok or img is None:
                    break
                yield Frame(i, self.info.timestamps_s[i], img)
                i += 1
        finally:
            cap.release()

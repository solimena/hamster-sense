"""Pose adapter protocol: scientific models stay behind this boundary."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Protocol, runtime_checkable

from hamstersense.io.video import VideoReader


class AdapterUnavailable(RuntimeError):
    """Optional dependency missing or upstream API/version mismatch."""


@dataclass(frozen=True)
class RawKeypoint:
    """One native landmark. x/y/confidence are None when the model gave nothing.

    Confidence is the model's raw score, never a calibrated probability.
    """

    x: float | None
    y: float | None
    confidence: float | None


@dataclass(frozen=True)
class FramePrediction:
    frame_index: int
    detected: bool  # False => model returned no detection for this frame
    keypoints: dict[str, RawKeypoint] = field(default_factory=dict)  # native names


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    adapter: str
    native_landmarks: tuple[str, ...]
    revision: str | None  # None => not recorded/unavailable
    license_note: str
    is_scientific_inference: bool
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "model_id": self.model_id,
            "adapter": self.adapter,
            "native_landmarks": list(self.native_landmarks),
            "revision": self.revision if self.revision else "unrecorded",
            "license_note": self.license_note,
            "is_scientific_inference": self.is_scientific_inference,
            "details": self.details,
        }


@runtime_checkable
class PoseEstimator(Protocol):
    def info(self) -> ModelInfo: ...

    def predict(self, video: VideoReader) -> Iterable[FramePrediction]:
        """Return predictions for frames the model processed (may omit frames)."""
        ...

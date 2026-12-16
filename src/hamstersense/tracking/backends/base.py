from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator, Protocol, runtime_checkable

import numpy as np

from ..types import Detection, Observation, Prompt


class BackendUnavailable(RuntimeError):
    """A library, weight file or device the backend needs is not available. Never silently replaced by another backend."""


@dataclass
class BackendInfo:
    id: str
    kind: str  # detector | tracker | baseline | test_only
    model_id: str = ""
    revision: str | None = None  # None => not recorded
    license_note: str = ""
    processing_transform: str = "none (works on original frame pixels)"
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "model_id": self.model_id, "revision": self.revision or "unrecorded", "license_note": self.license_note,
                "processing_transform": self.processing_transform, "details": self.details}


@runtime_checkable
class Detector(Protocol):
    def info(self) -> BackendInfo: ...

    def detect(self, image_bgr: np.ndarray, queries: tuple[str, ...]) -> list[Detection]: ...


@runtime_checkable
class VideoTracker(Protocol):
    """Follows the identified animal from ``prompt.frame_index`` to ``end_frame`` (exclusive) and reports one Observation per frame it can."""
    def info(self) -> BackendInfo: ...

    def track(self, video, prompt: Prompt, end_frame: int) -> Iterator[Observation]: ...

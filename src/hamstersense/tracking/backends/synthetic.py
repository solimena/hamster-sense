"""Deterministic synthetic scenes and oracle backends for CPU CI. TEST ONLY: oracle backends read the scene's ground truth, so they say nothing
about any real model. The scene deliberately contains static 'enclosure' structures that a naive detector would pick instead of the animal."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from ..types import Detection, Observation, Prompt
from .base import BackendInfo


@dataclass
class SyntheticVideo:
    """Duck-typed stand-in for ``io.video.VideoReader`` (info, frames(), sha256, path) plus ground truth."""
    scenario: str = "moving"  # moving | stationary | occlusion | exit | absent
    n: int = 120
    w: int = 320
    h: int = 240
    fps: float = 30.0
    seed: int = 0
    sha256: str = field(default="", init=False)
    path: str = "synthetic"

    def __post_init__(self):
        import hashlib
        self.sha256 = hashlib.sha256(f"{self.scenario}{self.n}{self.w}{self.h}{self.seed}".encode()).hexdigest()
        self.structures = [(20, 150, 110, 215), (200, 30, 300, 70)]  # x0, y0, x1, y1: a tunnel and a shelf (static)
        self.info = type("Info", (), {})()
        self.info.width, self.info.height, self.info.frame_count_decoded = self.w, self.h, self.n
        self.info.timestamps_s = [i / self.fps for i in range(self.n)]
        self.info.fps_nominal = self.fps
        self.info.to_dict = lambda: {"width_px": self.w, "height_px": self.h, "frame_count_decoded": self.n, "fps_nominal": self.fps,
                                     "resize_transform": "none", "coordinate_origin": "top-left"}

    def center(self, i: int) -> tuple[float, float]:
        t = i / max(1, self.n - 1)
        if self.scenario == "stationary":
            return 170.0, 120.0
        if self.scenario == "exit":
            return self.w * (0.1 + 1.3 * t) - 40, 120.0 + 20 * np.sin(6 * t)
        return 60 + 200 * t, 120 + 40 * np.sin(8 * t)

    def present(self, i: int) -> bool:
        if self.scenario == "absent":
            return False
        if self.scenario == "exit":
            cx, _ = self.center(i)
            return -20 < cx < self.w + 20 and (i < self.n * 0.5 or i > self.n * 0.7)
        return True

    def hidden(self, i: int) -> bool:
        return self.scenario == "occlusion" and 0.4 * self.n <= i < 0.55 * self.n

    def gt_mask(self, i: int) -> np.ndarray:
        m = np.zeros((self.h, self.w), np.uint8)
        if self.present(i) and not self.hidden(i):
            cx, cy = self.center(i)
            cv2.ellipse(m, (int(cx), int(cy)), (22, 14), 15, 0, 360, 1, -1)
        return m.astype(bool)

    def gt_box(self, i: int):
        m = self.gt_mask(i)
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        return (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))

    def render(self, i: int) -> np.ndarray:
        rng = np.random.default_rng(self.seed)
        img = np.full((self.h, self.w, 3), (170, 190, 200), np.uint8)  # floor
        img += rng.integers(0, 12, img.shape, dtype=np.uint8)
        for (x0, y0, x1, y1) in self.structures:
            cv2.rectangle(img, (x0, y0), (x1, y1), (60, 70, 75), -1)
        cv2.circle(img, (260, 170), 30, (90, 90, 140), 3)  # a wheel-like ring
        m = self.gt_mask(i)
        img[m] = (70, 110, 160)  # the animal (brownish), drawn over the floor; hidden frames show nothing of it
        return img

    def frames(self):
        from hamstersense.io.video import Frame
        for i in range(self.n):
            yield Frame(i, self.info.timestamps_s[i], self.render(i))

    def write_mp4(self, path) -> str:
        vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (self.w, self.h))
        for i in range(self.n):
            vw.write(self.render(i))
        vw.release()
        return str(path)


class OracleDetector:
    """Test-only. Returns the animal (when visible) with a high score and the static structures with LOWER scores, like a confused real detector."""
    def __init__(self, scene: SyntheticVideo, confuse: bool = True, animal_score: float = 0.8):
        self.scene, self.confuse, self.animal_score = scene, confuse, animal_score
        self._frame = 0

    def info(self) -> BackendInfo:
        return BackendInfo("oracle_detector", "test_only", "synthetic oracle", license_note="test only; reads scene ground truth")

    def at(self, i: int) -> "OracleDetector":
        self._frame = i
        return self

    def detect(self, image_bgr, queries):
        out = []
        b = self.scene.gt_box(self._frame)
        if b is not None:
            out.append(Detection(b, self.animal_score, queries[0] if queries else "hamster"))
        if self.confuse:
            for k, s in enumerate(self.scene.structures):
                out.append(Detection(tuple(float(v) for v in s), 0.35 + 0.05 * k, queries[0] if queries else "hamster"))
        return out


class OracleTracker:
    """Test-only tracker returning ground-truth masks, with optional injected failures (``drift_at``: jumps onto a structure from that frame)."""
    def __init__(self, scene: SyntheticVideo, drift_at: int | None = None, dropout: tuple[int, int] | None = None):
        self.scene, self.drift_at, self.dropout = scene, drift_at, dropout

    def info(self) -> BackendInfo:
        return BackendInfo("oracle_tracker", "test_only", "synthetic oracle", license_note="test only; reads scene ground truth")

    def track(self, video, prompt: Prompt, end_frame: int):
        for i in range(prompt.frame_index, min(end_frame, self.scene.n)):
            if self.dropout and self.dropout[0] <= i < self.dropout[1]:
                continue
            if self.drift_at is not None and i >= self.drift_at:
                x0, y0, x1, y1 = self.scene.structures[0]
                m = np.zeros((self.scene.h, self.scene.w), bool)
                m[y0:y1, x0:x1] = True
                yield Observation(i, m, None, 0.9)
                continue
            m = self.scene.gt_mask(i)
            yield Observation(i, m if m.any() else None, None, 0.9 if m.any() else None)

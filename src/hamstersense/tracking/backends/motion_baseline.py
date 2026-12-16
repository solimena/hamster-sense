"""Classical background-subtraction baseline (OpenCV MOG2). Runs on CPU with no model. It follows MOVING blobs only: a stationary animal fades into
the background model and is lost, and it cannot tell an animal from other moving things. It exists as the lower bound for the comparison."""
from __future__ import annotations

import cv2
import numpy as np

from ..types import Detection, Observation, Prompt
from .base import BackendInfo


def _components(fg: np.ndarray, min_area: int):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(fg, connectivity=8)
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] >= min_area:
            yield k, lab, stats[k], cents[k]


class MotionBaseline:
    def __init__(self, history: int = 60, var_threshold: float = 25.0, min_area_frac: float = 0.0008):
        self.history, self.var_threshold, self.min_area_frac = history, var_threshold, min_area_frac

    def info(self) -> BackendInfo:
        return BackendInfo("motion_mog2", "baseline", "OpenCV MOG2 background subtraction", license_note="OpenCV: Apache-2.0",
                           details={"history": self.history, "var_threshold": self.var_threshold, "limitation": "moving objects only; stationary animals vanish"})

    def _fg(self, sub, img):
        fg = sub.apply(img)
        fg = (fg == 255).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.morphologyEx(cv2.morphologyEx(fg, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)

    def detect_video(self, video, frame_indices: list[int]) -> dict[int, list[Detection]]:
        """Detections for selected frames (the model needs the frames before them to build its background)."""
        sub = cv2.createBackgroundSubtractorMOG2(self.history, self.var_threshold, False)
        want, out = set(frame_indices), {}
        h, w = video.info.height, video.info.width
        for fr in video.frames():
            fg = self._fg(sub, fr.image)
            if fr.index in want:
                dets = []
                for k, lab, st, cen in _components(fg, int(self.min_area_frac * w * h)):
                    dets.append(Detection((float(st[0]), float(st[1]), float(st[0] + st[2]), float(st[1] + st[3])), min(1.0, st[4] / (0.02 * w * h)), "moving object"))
                out[fr.index] = dets
            if fr.index >= max(want):
                break
        return out

    def track(self, video, prompt: Prompt, end_frame: int):
        sub = cv2.createBackgroundSubtractorMOG2(self.history, self.var_threshold, False)
        h, w = video.info.height, video.info.width
        last = None
        for fr in video.frames():
            fg = self._fg(sub, fr.image)
            if fr.index < prompt.frame_index:
                continue
            if fr.index >= end_frame:
                break
            comps = list(_components(fg, int(self.min_area_frac * w * h)))
            target = prompt.box and ((prompt.box[0] + prompt.box[2]) / 2, (prompt.box[1] + prompt.box[3]) / 2) if last is None else last
            if last is None and target is None and prompt.point:
                target = prompt.point
            best, bd = None, 1e18
            for k, lab, st, cen in comps:
                d = np.hypot(cen[0] - target[0], cen[1] - target[1]) if target else 1e18
                if d < bd:
                    best, bd = (k, lab, st, cen), d
            limit = 0.25 * max(w, h)
            if best is None or bd > limit:
                last = last  # keep searching around the last position
                yield Observation(fr.index, None, None, None)
                continue
            k, lab, st, cen = best
            last = (float(cen[0]), float(cen[1]))
            yield Observation(fr.index, lab == k, None, None)

"""Synthetic stand-in 'model' for the browser tests and the screenshots. NOT a pose model and NOT scientific output.

It puts every landmark on a deterministic ring around the brightest blob of the synthetic clip, with deterministic pseudo-confidences (some below
the 0.5 threshold) so that the UI shows every marker class. ``delay_s`` holds the Processing screen open long enough to look at it.
"""

from __future__ import annotations

import math
import time

import numpy as np
from hamstersense.pose.protocol import FramePrediction, RawKeypoint
from hamstersense.pose.synthetic import SyntheticAdapter


class VisualAdapter:
    def __init__(self, delay_s: float = 0.0):
        self.delay_s = delay_s

    def info(self):
        return SyntheticAdapter().info()

    def predict(self, video):
        names = self.info().native_landmarks
        first = True
        for fr in video.frames():
            if first and self.delay_s:
                time.sleep(self.delay_s)
            first = False
            g = fr.image.min(axis=2)
            ys, xs = np.nonzero(g > 200)
            if len(xs) == 0:
                yield FramePrediction(fr.index, False, {})
                continue
            cx, cy = float(xs.mean()), float(ys.mean())
            pts = {}
            for i, n in enumerate(names):
                a = 2 * math.pi * i / len(names)
                r = 18 + 10 * (i % 3)
                conf = 0.22 + 0.74 * (((i * 37 + fr.index * 3) % 100) / 100)
                pts[n] = RawKeypoint(cx + r * math.cos(a), cy + r * math.sin(a), round(conf, 3))
            yield FramePrediction(fr.index, True, pts)

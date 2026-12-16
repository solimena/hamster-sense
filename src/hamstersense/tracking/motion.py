"""Measurable, unvalidated movement descriptors from a reliable track. They use TRACKED frames only; everything else is unknown (not inactivity).

Units are image pixels: there is no spatial calibration, so no cm, no speed in physical units. These descriptors are *inputs for future indicators*:
they are not health measures, are not validated, and when surfaced to the owner they become GREY automated observations (health/rules.py).
"""
from __future__ import annotations

import math
from statistics import median

from .gate import GateReport
from .types import TrackResult, TrackState

MOVING_BODY_LENGTHS_PER_S = 0.5  # product parameter: displacement faster than half a body length per second counts as 'moving'


def descriptors(res: TrackResult, gate: GateReport) -> dict:
    tracked = [f for f in res.frames if f.state == TrackState.TRACKED and f.centroid is not None]
    n = len(res.frames)
    out = {"schema": "hamstersense.motion/1", "unit": "image pixels (no calibration)", "n_frames": n, "n_tracked": len(tracked),
           "n_unknown": n - len(tracked), "gate_reliable": gate.reliable, "validated": False}
    if not gate.reliable or len(tracked) < 2:
        out.update({"available": False, "reason": "identification not reliable" if not gate.reliable else "fewer than 2 tracked frames"})
        return out
    body = math.sqrt(median(f.area_px for f in tracked if f.area_px))
    path = 0.0
    moving = steps = 0
    for a, b in zip(tracked, tracked[1:]):
        dt = b.timestamp_s - a.timestamp_s
        if b.frame_index - a.frame_index != 1 or dt <= 0:
            continue  # a gap between tracked frames is unknown: no distance is invented across it
        dist = math.hypot(b.centroid[0] - a.centroid[0], b.centroid[1] - a.centroid[1])
        path += dist
        steps += 1
        moving += (dist / dt) / body > MOVING_BODY_LENGTHS_PER_S
    out.update({"available": True, "body_length_px_estimate": round(body, 1), "path_length_px_in_contiguous_tracked_steps": round(path, 1),
                "contiguous_steps_used": steps, "fraction_of_steps_moving": None if steps == 0 else round(moving / steps, 3),
                "mean_mask_area_px": round(sum(f.area_px for f in tracked if f.area_px) / len(tracked), 1),
                "note": "descriptors cover contiguous TRACKED steps only; gaps, occlusion and out-of-frame time are unknown, not inactivity"})
    return out

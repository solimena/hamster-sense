"""Per-frame state rules: backend observations -> TrackState with explicit reasons. Deterministic, documented, unvalidated."""
from __future__ import annotations

from statistics import median

import numpy as np

from .types import FrameTrack, Observation, TrackingConfig, TrackState, mask_to_rle


def _stats(o: Observation, w: int, h: int):
    """(box, centroid, area_px) from the mask when present, else from the box."""
    if o.mask is not None and o.mask.any():
        ys, xs = np.nonzero(o.mask)
        box = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
        return box, (float(xs.mean()), float(ys.mean())), int(o.mask.sum())
    if o.box is not None:
        x0, y0, x1, y1 = o.box
        return o.box, ((x0 + x1) / 2, (y0 + y1) / 2), int(max(0.0, x1 - x0) * max(0.0, y1 - y0))
    return None, None, None


def _touches_border(box, w, h, margin_frac) -> bool:
    m = margin_frac * max(w, h)
    return box[0] <= m or box[1] <= m or box[2] >= w - m or box[3] >= h - m


def classify(observations: dict[int, Observation], timestamps: list[float], size: tuple[int, int], cfg: TrackingConfig,
             start_frame: int = 0, end_frame: int | None = None, selected: bool = True, keep_masks: bool = True) -> list[FrameTrack]:
    """State per frame in [start_frame, end_frame). Frames without an observation are treated as 'nothing found'."""
    w, h = size
    end = len(timestamps) if end_frame is None else end_frame
    out: list[FrameTrack] = []
    areas: list[int] = []  # areas of recent TRACKED frames
    last_centroid = None
    last_box = None
    ever_tracked = False
    gap = 0  # frames since the last TRACKED frame
    for i in range(start_frame, end):
        ft = FrameTrack(i, timestamps[i], TrackState.ABSENT)
        if not selected:
            ft.state, ft.reasons = TrackState.NOT_SELECTED, ["no_identification"]
            out.append(ft)
            continue
        o = observations.get(i)
        box, cen, area = _stats(o, w, h) if o is not None else (None, None, None)
        found = box is not None and area is not None and area > 0
        if not found:
            gap += 1
            near_border = last_box is not None and _touches_border(last_box, w, h, cfg.border_margin_frac * 4)
            if not ever_tracked:
                ft.state, ft.reasons = TrackState.ABSENT, ["nothing_found"]
            elif gap > cfg.lost_after_frames:
                ft.state, ft.reasons = TrackState.LOST, ["not_found_too_long"]
            elif near_border:
                ft.state, ft.reasons = TrackState.OUT_OF_FRAME, ["last_seen_at_border"]
            else:
                ft.state, ft.reasons = TrackState.OCCLUDED, ["not_found_after_mid_frame"]
            out.append(ft)
            continue
        ft.box, ft.centroid, ft.area_px, ft.score = box, cen, area, o.score
        if keep_masks and o.mask is not None:
            ft.mask_rle = mask_to_rle(o.mask)
        reasons: list[str] = []
        state = TrackState.TRACKED
        if o.score is not None and o.score < cfg.min_score:
            state, reasons = TrackState.UNCERTAIN, reasons + ["low_backend_score"]
        frac = area / float(w * h)
        if frac < cfg.min_area_frac:
            state, reasons = TrackState.UNCERTAIN, reasons + ["implausibly_small"]
        elif frac > cfg.max_area_frac:
            state, reasons = TrackState.UNCERTAIN, reasons + ["implausibly_large"]
        if areas:
            ref = median(areas[-cfg.recent_window:])
            if area < cfg.occlusion_area_ratio * ref:
                state = TrackState.OCCLUDED if state == TrackState.TRACKED else state
                reasons.append("area_dropped_vs_recent")
                if _touches_border(box, w, h, cfg.border_margin_frac):
                    state, reasons = TrackState.OUT_OF_FRAME, [r for r in reasons if r != "area_dropped_vs_recent"] + ["shrinking_at_border"]
            if area > cfg.growth_area_ratio * ref and state == TrackState.TRACKED:
                state, reasons = TrackState.UNCERTAIN, reasons + ["area_grew_vs_recent"]  # e.g. the mask slid onto a tunnel, shelf or wheel
            if last_centroid is not None and state == TrackState.TRACKED:
                body = max(1.0, float(np.sqrt(ref)))
                if np.hypot(cen[0] - last_centroid[0], cen[1] - last_centroid[1]) > cfg.max_jump_body_lengths * body * (1 + gap):
                    state, reasons = TrackState.UNCERTAIN, reasons + ["centroid_jump"]
        ft.state, ft.reasons = state, reasons
        if state == TrackState.TRACKED:
            areas.append(area)
            last_centroid, last_box, gap, ever_tracked = cen, box, 0, True
        else:
            gap += 1
        out.append(ft)
    return out

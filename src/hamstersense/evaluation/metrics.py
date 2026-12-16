"""Metrics against annotations. Definitions are fixed here and repeated in the report; nothing is tuned to the data."""
from __future__ import annotations

import numpy as np

from hamstersense.tracking import TrackResult, TrackState, mask_from_rle
from hamstersense.tracking.pipeline import iou

from .annotations import Annotation

IOU_MATCH = 0.5  # detection match threshold (conventional; a fixed choice, not tuned)
WRONG_OBJECT_IOU = 0.1  # a TRACKED box overlapping the annotated animal below this is counted as 'on another object'


def _mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    u = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / u) if u else 0.0


def _box_mask(box, shape):
    m = np.zeros(shape, bool)
    m[int(box[1]):int(np.ceil(box[3])), int(box[0]):int(np.ceil(box[2]))] = True
    return m


def evaluate_track(res: TrackResult, ann: Annotation) -> dict:
    """Per-video metrics. 'Predicted present' means state TRACKED (UNCERTAIN/OCCLUDED/... count as 'the system declined to say it is the animal')."""
    by = {f.frame_index: f for f in res.frames}
    tp = fp = fn = tn = wrong_pos = wrong_obj = 0
    box_ious: list[float] = []
    mask_ious: list[float] = []
    occluded_marked_tracked = occluded_total = 0
    absent_total = absent_fp = 0
    for i, g in sorted(ann.frames.items()):
        f = by.get(i)
        if f is None:
            continue
        pred = f.state == TrackState.TRACKED and f.box is not None
        if g["present"]:
            if g.get("occluded"):
                occluded_total += 1
                occluded_marked_tracked += bool(pred)
            if not pred:
                fn += 1
                continue
            v = iou(f.box, g["box"])
            box_ious.append(v)
            if v >= IOU_MATCH:
                tp += 1
            else:
                fp += 1
                fn += 1
                wrong_pos += 1
                wrong_obj += v < WRONG_OBJECT_IOU
            if f.mask_rle is not None and g.get("mask_rle") is not None:
                mask_ious.append(_mask_iou(mask_from_rle(f.mask_rle), mask_from_rle(g["mask_rle"])))
            elif f.mask_rle is not None:
                m = mask_from_rle(f.mask_rle)
                mask_ious.append(_mask_iou(m, _box_mask(g["box"], m.shape)))  # box-only reference: IoU of mask vs annotated box (reported separately)
        else:
            absent_total += 1
            if pred:
                fp += 1
                absent_fp += 1
            else:
                tn += 1
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    lost_events = sum(1 for a, b in zip(res.frames, res.frames[1:]) if b.state == TrackState.LOST and a.state != TrackState.LOST)
    n_present = sum(1 for g in ann.frames.values() if g["present"])
    return {
        "n_annotated_frames": len(ann.frames), "n_present": n_present, "n_absent": absent_total,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": p, "recall": r,
        "f1": None if not p or not r else 2 * p * r / (p + r),
        "detection_accuracy": (tp + tn) / max(1, tp + tn + fp + fn - wrong_pos),  # wrong-location counts once as an error
        "false_positive_rate_on_absent_frames": None if absent_total == 0 else absent_fp / absent_total,
        "mean_box_iou_on_tracked_present": None if not box_ious else float(np.mean(box_ious)),
        "mean_mask_iou": None if not mask_ious else float(np.mean(mask_ious)),
        "mask_iou_reference": "annotated mask where given, otherwise annotated box (weaker)" if mask_ious else None,
        "wrong_object_frames": wrong_obj, "wrong_position_frames": wrong_pos, "lost_events": lost_events,
        "occluded_frames_annotated": occluded_total, "occluded_frames_reported_tracked": occluded_marked_tracked,
        "state_counts": res.counts(), "needs_selection": res.needs_selection,
        "definitions": {"predicted_present": "state == tracked", "match": f"box IoU >= {IOU_MATCH}", "wrong_object": f"tracked box IoU < {WRONG_OBJECT_IOU} with annotated animal"},
    }


def aggregate(per_video: list[dict]) -> dict:
    keys = ("tp", "fp", "fn", "tn", "wrong_object_frames", "wrong_position_frames", "lost_events")
    out = {k: sum(v[k] for v in per_video) for k in keys}
    tp, fp, fn = out["tp"], out["fp"], out["fn"]
    out["precision"] = tp / (tp + fp) if tp + fp else None
    out["recall"] = tp / (tp + fn) if tp + fn else None
    ious = [v["mean_mask_iou"] for v in per_video if v["mean_mask_iou"] is not None]
    out["mean_mask_iou_over_videos"] = float(np.mean(ious)) if ious else None
    out["n_videos"] = len(per_video)
    return out

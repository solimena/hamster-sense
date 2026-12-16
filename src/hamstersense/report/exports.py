"""Versioned CSV/JSON exports (FR-04). Raw predictions are never overwritten by filtered values."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from hamstersense.pose.protocol import FramePrediction, ModelInfo
from hamstersense.schema import (
    POSE_COLUMNS,
    QUALITY_COLUMNS,
    SCHEMA_VERSION,
    ALL_STATUSES,
    STATUS_IDENTITY_UNRELIABLE,
    STATUS_INVALID,
    STATUS_LOW_CONFIDENCE,
    STATUS_MISSING,
    STATUS_NO_DETECTION,
    STATUS_NOT_PROCESSED,
    STATUS_OK,
    STATUS_OUTSIDE_ANIMAL,
    STATUS_UNSUPPORTED_VIEW,
    SUPPORTED_VIEWS,
)


def build_pose_rows(
    session_id: str,
    timestamps_s: list[float],
    predictions: list[FramePrediction],
    model: ModelInfo,
    camera_view: str,
    confidence_threshold: float,
    frame_size: tuple[int, int] | None = None,
    identity=None,
    mask_dilation_px: int = 15,
) -> list[dict]:
    """One row per (frame, native landmark). Invalid/missing coordinates are null (None).

    Values the schema cannot represent (non-finite, confidence outside [0, 1], coordinates outside
    ``frame_size`` = (width, height)) are NOT retained: status ``invalid_prediction``, nulls, valid=false.
    """
    by_frame = {p.frame_index: p for p in predictions}
    tracked, masks = _identity_lookup(identity, mask_dilation_px)
    view_ok = camera_view in SUPPORTED_VIEWS
    rows: list[dict] = []
    for i, ts in enumerate(timestamps_s):
        pred = by_frame.get(i)
        for lm in model.native_landmarks:
            row = {
                "schema_version": SCHEMA_VERSION,
                "session_id": session_id,
                "frame_index": i,
                "timestamp_s": ts,
                "landmark": lm,
                "x_px": None,
                "y_px": None,
                "confidence": None,
                "status": STATUS_NOT_PROCESSED,
                "valid": False,
                "model_id": model.model_id,
            }
            if pred is not None:
                kp = pred.keypoints.get(lm)
                if not pred.detected:
                    row["status"] = STATUS_NO_DETECTION
                elif kp is None or kp.x is None or kp.y is None or kp.confidence is None:
                    row["status"] = STATUS_MISSING
                elif not _plausible(kp, frame_size):
                    row["status"] = STATUS_INVALID
                else:
                    row["x_px"], row["y_px"], row["confidence"] = kp.x, kp.y, kp.confidence
                    if identity is not None and i not in tracked:
                        row["status"] = STATUS_IDENTITY_UNRELIABLE  # raw kept, never accepted: the animal was not reliably identified here
                    elif identity is not None and i in masks and not _inside(masks[i], kp.x, kp.y):
                        row["status"] = STATUS_OUTSIDE_ANIMAL
                    elif not view_ok:
                        row["status"] = STATUS_UNSUPPORTED_VIEW
                    elif kp.confidence < confidence_threshold:
                        row["status"] = STATUS_LOW_CONFIDENCE
                    else:
                        row["status"] = STATUS_OK
                        row["valid"] = True
            rows.append(row)
    return rows


def _identity_lookup(identity, dilation_px: int):
    """(set of TRACKED frame indices, {frame: dilated bool mask}) from a tracking.TrackResult, or (set(), {}) without one."""
    if identity is None:
        return set(), {}
    import cv2
    from hamstersense.tracking import TrackState, mask_from_rle
    tracked, masks = set(), {}
    for f in identity.frames:
        if f.state == TrackState.TRACKED:
            tracked.add(f.frame_index)
            if f.mask_rle is not None:
                m = mask_from_rle(f.mask_rle).astype("uint8")
                if dilation_px > 0:
                    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)))
                masks[f.frame_index] = m.astype(bool)
    return tracked, masks


def _inside(mask, x: float, y: float) -> bool:
    xi, yi = int(x), int(y)
    return 0 <= yi < mask.shape[0] and 0 <= xi < mask.shape[1] and bool(mask[yi, xi])


def _plausible(kp, frame_size) -> bool:
    vals = (kp.x, kp.y, kp.confidence)
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return False
    if not 0.0 <= kp.confidence <= 1.0:
        return False
    if frame_size is not None and not (0.0 <= kp.x < frame_size[0] and 0.0 <= kp.y < frame_size[1]):
        return False
    return True


def _fmt(col: str, v):
    if v is None:
        return ""
    if col == "timestamp_s":
        return f"{v:.6f}"
    if col in ("x_px", "y_px"):
        return f"{v:.3f}"
    if col == "confidence":
        return f"{v:.4f}"
    if col == "valid":
        return "true" if v else "false"
    return v


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([_fmt(c, r.get(c)) for c in columns])


def write_pose_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, POSE_COLUMNS, rows)


def write_quality_csv(path: Path, rows: list[dict]) -> None:
    write_csv(path, QUALITY_COLUMNS, rows)


def write_json(path: Path, obj: dict) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")


def _finite_or_none(raw: str, what: str, ln: int) -> float | None:
    if raw == "":
        return None
    try:
        v = float(raw)
    except ValueError as e:
        raise ValueError(f"pose CSV line {ln}: {what} is not a number: {raw!r}") from e
    if not math.isfinite(v):
        raise ValueError(f"pose CSV line {ln}: {what} is not finite: {raw!r}")
    return v


def read_pose_csv(path: str | Path, frame_size: tuple[int, int] | None = None) -> list[dict]:
    """Strictly parse a pose CSV (empty -> None).

    Rejects malformed schema, unknown statuses, non-finite or out-of-range values, inconsistent
    valid/status, and duplicate (session, frame, landmark) keys.
    """
    out, seen = [], set()
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != POSE_COLUMNS:
            raise ValueError(f"unexpected pose CSV columns: {rd.fieldnames}")
        for ln, r in enumerate(rd, start=2):
            if r["schema_version"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
                raise ValueError(f"pose CSV line {ln}: unsupported schema_version {r['schema_version']}")
            if r["status"] not in ALL_STATUSES:
                raise ValueError(f"pose CSV line {ln}: unknown status {r['status']!r}")
            if r["valid"] not in ("true", "false"):
                raise ValueError(f"pose CSV line {ln}: valid must be true/false")
            try:
                frame, ts = int(r["frame_index"]), float(r["timestamp_s"])
            except ValueError as e:
                raise ValueError(f"pose CSV line {ln}: {e}") from e
            if frame < 0 or not math.isfinite(ts):
                raise ValueError(f"pose CSV line {ln}: invalid frame_index/timestamp")
            x, y = _finite_or_none(r["x_px"], "x_px", ln), _finite_or_none(r["y_px"], "y_px", ln)
            c = _finite_or_none(r["confidence"], "confidence", ln)
            if (x is None) != (y is None):
                raise ValueError(f"pose CSV line {ln}: x_px/y_px must both be set or both empty")
            if c is not None and not 0.0 <= c <= 1.0:
                raise ValueError(f"pose CSV line {ln}: confidence {c} outside [0, 1]")
            if frame_size is not None and x is not None and not (0 <= x < frame_size[0] and 0 <= y < frame_size[1]):
                raise ValueError(f"pose CSV line {ln}: coordinates ({x}, {y}) outside the frame {frame_size}")
            valid = r["valid"] == "true"
            if valid and (r["status"] != "ok" or x is None or c is None):
                raise ValueError(f"pose CSV line {ln}: valid=true requires status ok and values")
            key = (r["session_id"], frame, r["landmark"])
            if key in seen:
                raise ValueError(f"pose CSV line {ln}: duplicate key {key}")
            seen.add(key)
            out.append({**r, "frame_index": frame, "timestamp_s": ts, "x_px": x, "y_px": y,
                        "confidence": c, "valid": valid})  # fmt: skip
    return out


def detection_summary(rows: list[dict], n_frames: int, view_supported: bool = True, threshold: float | None = None) -> dict:
    """Counts of what the model actually returned, kept apart from view eligibility. Describes output only, never accuracy or success.

    Four different things are reported and must not be mixed up:
    raw detection (the model returned a coordinate), raw confidence at/above the threshold (an exploratory statistic that does not
    depend on the camera view), supported-view eligibility (a property of the declared setup, not of the model) and accepted
    keypoints (both of the above, i.e. valid=true). Anatomical accuracy is not computed here at all.
    """
    per: dict[int, set[str]] = {}
    for r in rows:
        per.setdefault(r["frame_index"], set()).add(r["status"])
    raw_statuses = {"ok", "low_confidence", "unsupported_view"}
    any_raw = sum(1 for s in per.values() if s & raw_statuses)
    any_ok = sum(1 for s in per.values() if "ok" in s)
    no_det = sum(1 for s in per.values() if s == {"no_detection"})
    not_proc = sum(1 for s in per.values() if s == {"not_processed"})
    raw_rows = [r for r in rows if r.get("x_px") is not None and r.get("confidence") is not None]
    at_thr = [r for r in raw_rows if threshold is not None and r["confidence"] >= threshold]
    frames_at = len({r["frame_index"] for r in at_thr})
    if any_raw == 0:
        outcome = "zero_detections"
    elif not view_supported:
        outcome = "detections_present_view_unsupported"
    elif any_ok == 0:
        outcome = "detections_present_none_accepted"
    else:
        outcome = "accepted_keypoints_present"
    return {
        "frames_total": n_frames,
        "frames_with_any_raw_keypoint": any_raw,
        "raw_keypoints_total": len(raw_rows),
        "raw_keypoints_possible": len(rows),
        "confidence_threshold": threshold,
        "frames_with_raw_keypoint_at_or_above_threshold": frames_at if threshold is not None else None,
        "raw_keypoints_at_or_above_threshold": len(at_thr) if threshold is not None else None,
        "view_supported": bool(view_supported),
        "frames_with_accepted_keypoint": any_ok,
        "frames_no_detection": no_det,
        "frames_not_processed": not_proc,
        "accepted_keypoints_total": sum(1 for r in rows if r["valid"]),
        "outcome": outcome,
        "note": "describes model output only; raw coverage, threshold coverage, view eligibility and accepted keypoints are different measures. "
                "A non-empty CSV or accepted keypoints are not evidence of correct detection or accuracy, and zero detections is a valid outcome to record",
    }  # fmt: skip

"""Versioned CSV/JSON exports (FR-04). Raw predictions are never overwritten by filtered values."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from hamstersense.pose.protocol import FramePrediction, ModelInfo
from hamstersense.schema import (
    POSE_COLUMNS,
    QUALITY_COLUMNS,
    SCHEMA_VERSION,
    STATUS_LOW_CONFIDENCE,
    STATUS_MISSING,
    STATUS_NO_DETECTION,
    STATUS_NOT_PROCESSED,
    STATUS_OK,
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
) -> list[dict]:
    """One row per (frame, native landmark). Invalid/missing coordinates are null (None)."""
    by_frame = {p.frame_index: p for p in predictions}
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
                else:
                    row["x_px"], row["y_px"], row["confidence"] = kp.x, kp.y, kp.confidence
                    if not view_ok:
                        row["status"] = STATUS_UNSUPPORTED_VIEW
                    elif kp.confidence < confidence_threshold:
                        row["status"] = STATUS_LOW_CONFIDENCE
                    else:
                        row["status"] = STATUS_OK
                        row["valid"] = True
            rows.append(row)
    return rows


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


def read_pose_csv(path: str | Path) -> list[dict]:
    """Parse a pose CSV back into typed rows (empty -> None)."""
    out = []
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != POSE_COLUMNS:
            raise ValueError(f"unexpected pose CSV columns: {rd.fieldnames}")
        for r in rd:
            if r["schema_version"].split(".")[0] != SCHEMA_VERSION.split(".")[0]:
                raise ValueError(f"unsupported schema_version {r['schema_version']}")
            out.append(
                {
                    **r,
                    "frame_index": int(r["frame_index"]),
                    "timestamp_s": float(r["timestamp_s"]),
                    "x_px": float(r["x_px"]) if r["x_px"] != "" else None,
                    "y_px": float(r["y_px"]) if r["y_px"] != "" else None,
                    "confidence": float(r["confidence"]) if r["confidence"] != "" else None,
                    "valid": r["valid"] == "true",
                }
            )
    return out

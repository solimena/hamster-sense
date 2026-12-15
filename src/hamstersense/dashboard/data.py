"""Data layer of the dashboard: pure functions over a loaded run (no plotting, no side effects)."""

from __future__ import annotations

import csv
import json
import statistics
from dataclasses import dataclass, field
from pathlib import Path

from hamstersense.report.exports import read_pose_csv
from hamstersense.schema import (
    LIMITATIONS,
    STATUS_INVALID,
    STATUS_LOW_CONFIDENCE,
    STATUS_MISSING,
    STATUS_NO_DETECTION,
    STATUS_NOT_PROCESSED,
    STATUS_OK,
    STATUS_UNSUPPORTED_VIEW,
)

STATUS_ORDER = (STATUS_OK, STATUS_LOW_CONFIDENCE, STATUS_UNSUPPORTED_VIEW, STATUS_INVALID, STATUS_MISSING,
                STATUS_NO_DETECTION, STATUS_NOT_PROCESSED)  # fmt: skip
STATUS_TEXT = {
    STATUS_OK: "accepted (confidence >= pipeline threshold)",
    STATUS_LOW_CONFIDENCE: "low confidence (raw value kept, not accepted)",
    STATUS_UNSUPPORTED_VIEW: "unsupported declared view (raw value kept, not accepted)",
    STATUS_INVALID: "invalid prediction (non-finite, out of range or out of frame; nulled)",
    STATUS_MISSING: "missing (model returned no value for this landmark)",
    STATUS_NO_DETECTION: "no detection in this frame",
    STATUS_NOT_PROCESSED: "frame not processed by the model",
}

MODEL_CONFIDENCE_NOTE = ("Model confidence is the model's own raw score for a point. It is not a probability and not an "
                         "accuracy measurement: a point can be confident and wrong.")
COVERAGE_NOTE = ("Detection coverage is the share of frames with an accepted keypoint (confidence >= the pipeline threshold). "
                 "It says how often the model returned a usable-looking point, not whether the point is anatomically correct.")
ACCURACY_NOTE = ("Anatomical accuracy can only be measured against independent manual reference annotations of a predeclared "
                 "sample, evaluated by `hamstersense evaluate`. Until then it is NOT EVALUATED, and nothing on the other "
                 "tabs substitutes for it.")
VIEW_THRESHOLD_NOTE = ("The visualization threshold only changes what is drawn. It does not change raw predictions, the pipeline "
                       "acceptance threshold used for the exports, the evaluation threshold, or any evaluation result.")


@dataclass
class RunData:
    run_dir: Path
    metadata: dict
    summary: dict
    pose: list[dict]
    quality: list[dict]
    evaluation: dict | None = None
    provenance: dict | None = None
    landmarks: list[str] = field(default_factory=list)
    n_frames: int = 0
    timestamps: list[float] = field(default_factory=list)

    @property
    def session_id(self) -> str:
        return self.metadata["session_id"]

    @property
    def pipeline_threshold(self) -> float:
        return float(self.metadata["config"]["confidence_threshold"])


def _read_quality_csv(path: Path) -> list[dict]:
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out.append({**r, "frame_index": int(r["frame_index"]), "timestamp_s": float(r["timestamp_s"]),
                        "blur_laplacian_var": float(r["blur_laplacian_var"]),
                        "mean_luminance": float(r["mean_luminance"])})  # fmt: skip
    return out


def load_run(run_dir: str | Path, evaluation_path: str | Path | None = None) -> RunData:
    """Load a finished run read-only. Raises FileNotFoundError/ValueError with an actionable message."""
    d = Path(run_dir)
    for name in ("metadata.json", "pose.csv", "quality_frames.csv", "quality_summary.json"):
        if not (d / name).is_file():
            raise FileNotFoundError(f"{name} missing in {d}: the analysis did not finish or the folder is not a HamsterSense run")
    meta = json.loads((d / "metadata.json").read_text())
    summary = json.loads((d / "quality_summary.json").read_text())
    pose = read_pose_csv(d / "pose.csv", frame_size=(meta["video"]["width_px"], meta["video"]["height_px"]))
    quality = _read_quality_csv(d / "quality_frames.csv")
    n = int(meta["video"]["frame_count_decoded"])
    if len(quality) != n or any(r["frame_index"] >= n for r in pose):
        raise ValueError("pose/quality exports disagree with the metadata frame count")
    ev = None
    if evaluation_path is not None and Path(evaluation_path).is_file():
        ev = json.loads(Path(evaluation_path).read_text())
    prov = None
    if (d / "provenance_notebook.json").is_file():
        prov = json.loads((d / "provenance_notebook.json").read_text())
    return RunData(d, meta, summary, pose, quality, ev, prov, list(meta["model"]["native_landmarks"]), n,
                   [r["timestamp_s"] for r in quality])  # fmt: skip


def default_landmarks(run: RunData) -> list[str]:
    """Landmarks plotted by default (the full list stays selectable): the proposed core set if present, else the first 5."""
    preferred = [lm for lm in ("nose", "left_ear", "right_ear", "mouse_center", "snout", "left_ear_base",
                               "right_ear_base", "torso_center") if lm in run.landmarks]
    return preferred or run.landmarks[:5]


def _cells(run: RunData, lm: str) -> list[dict]:
    rows = sorted((r for r in run.pose if r["landmark"] == lm), key=lambda r: r["frame_index"])
    if len(rows) != run.n_frames:
        raise ValueError(f"landmark {lm!r}: {len(rows)} rows for {run.n_frames} frames")
    return rows


def confidence_series(run: RunData, lm: str) -> dict:
    """Raw model confidence per frame (None where the model gave no value). Never filtered or modified."""
    rows = _cells(run, lm)
    return {"frame": [r["frame_index"] for r in rows], "t": [r["timestamp_s"] for r in rows],
            "confidence": [r["confidence"] for r in rows], "status": [r["status"] for r in rows]}  # fmt: skip


def status_counts(run: RunData, lm: str | None = None) -> dict[str, int]:
    rows = run.pose if lm is None else [r for r in run.pose if r["landmark"] == lm]
    c = {s: 0 for s in STATUS_ORDER}
    for r in rows:
        c[r["status"]] += 1
    return c


def coverage_table(run: RunData) -> list[dict]:
    """Per landmark: status counts and detection coverage (accepted frames / all frames). Not accuracy."""
    out = []
    for lm in run.landmarks:
        c = status_counts(run, lm)
        out.append({"landmark": lm, "frames": run.n_frames, "accepted": c[STATUS_OK],
                    "coverage": c[STATUS_OK] / run.n_frames if run.n_frames else None, **{f"n_{k}": v for k, v in c.items()}})  # fmt: skip
    return out


def observation_totals(run: RunData) -> dict:
    c = status_counts(run)
    total = sum(c.values())
    return {"cells": total, "counts": c, "fractions": {k: (v / total if total else None) for k, v in c.items()}}


def threshold_view(run: RunData, lm: str, threshold: float) -> dict:
    """DISPLAY-ONLY statistic: how many raw confidences are at/above a user-chosen visualization threshold."""
    conf = [c for c in confidence_series(run, lm)["confidence"] if c is not None]
    hi = sum(1 for c in conf if c >= threshold)
    return {"threshold": threshold, "frames_with_value": len(conf), "at_or_above": hi, "below": len(conf) - hi,
            "fraction_of_frames_with_value": hi / len(conf) if conf else None,
            "fraction_of_all_frames": hi / run.n_frames if run.n_frames else None}  # fmt: skip


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"min": None, "median": None, "max": None}
    return {"min": min(vals), "median": statistics.median(vals), "max": max(vals)}


def quality_stats(run: RunData) -> dict:
    q = run.quality
    checks = ("blur", "light", "camera_movement", "occlusion", "out_of_frame", "view")
    counts = {c: {} for c in checks}
    for r in q:
        for c in checks:
            counts[c][r[c]] = counts[c].get(r[c], 0) + 1
    return {
        "blur_laplacian_var": _stats([r["blur_laplacian_var"] for r in q]),
        "mean_luminance": _stats([r["mean_luminance"] for r in q]),
        "frame_checks": counts,
        "unknown_checks": list(run.summary["checks_unknown_or_not_implemented"]),
        "thresholds": run.summary["quality_thresholds"],
    }


def overview(run: RunData) -> dict:
    v, m = run.metadata["video"], run.metadata
    return {"session_id": run.session_id, "source_sha256": m["source"]["sha256"], "video": v,
            "camera_view": m["camera_view"], "model": m["model"], "detection_summary": run.summary["detection_summary"],
            "pipeline_threshold": run.pipeline_threshold, "calibration": m["calibration"],
            "independent_sample": m.get("independent_sample"), "software": m["software"],
            "processing": m["processing"], "warnings": run.summary.get("warnings", [])}  # fmt: skip


def evaluation_view(run: RunData) -> dict:
    ev = run.evaluation
    if ev is None:
        return {"status": "NOT_EVALUATED", "loaded": False,
                "reasons": ["no independent reference annotations have been evaluated in this session"],
                "claim_blockers": ["scientific validation is not claimed",
                                   "real-model outcome, human failure review and independent annotation are all still required"],
                "groups": None}
    return {"status": ev["status"], "loaded": True, "reasons": list(ev.get("reasons", [])),
            "claim_blockers": list(ev.get("claim_blockers", [])), "groups": ev.get("groups"),
            "warnings": list(ev.get("warnings", [])), "mapping": ev.get("landmark_mapping", {}).get("status")}  # fmt: skip


def review_frame_pairs(run: RunData) -> list[dict]:
    """Model-informed review frames only (never the independent sample): index, reason, raw and overlay paths."""
    idx = run.run_dir / "review_frames" / "index.csv"
    if not idx.is_file():
        return []
    out = []
    for r in csv.DictReader(open(idx, newline="")):
        i = int(r["frame_index"])
        raw = run.run_dir / "review_frames" / f"frame_{i:06d}_raw.png"
        ov = run.run_dir / "review_frames" / f"frame_{i:06d}_overlay.png"
        out.append({"frame_index": i, "reason": r["reason"], "sample_kind": r.get("sample_kind", "model_informed"),
                    "raw": raw if raw.is_file() else None, "overlay": ov if ov.is_file() else None})  # fmt: skip
    return out

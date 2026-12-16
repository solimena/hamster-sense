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
    STATUS_IDENTITY_UNRELIABLE,
    STATUS_INVALID,
    STATUS_LOW_CONFIDENCE,
    STATUS_MISSING,
    STATUS_NO_DETECTION,
    STATUS_NOT_PROCESSED,
    STATUS_OK,
    STATUS_OUTSIDE_ANIMAL,
    STATUS_UNSUPPORTED_VIEW,
)

STATUS_ORDER = (STATUS_OK, STATUS_LOW_CONFIDENCE, STATUS_UNSUPPORTED_VIEW, STATUS_INVALID, STATUS_MISSING,
                STATUS_NO_DETECTION, STATUS_NOT_PROCESSED, STATUS_IDENTITY_UNRELIABLE, STATUS_OUTSIDE_ANIMAL)  # fmt: skip
STATUS_TEXT = {
    STATUS_OK: "accepted (confidence >= pipeline threshold)",
    STATUS_LOW_CONFIDENCE: "low confidence (raw value kept, not accepted)",
    STATUS_UNSUPPORTED_VIEW: "unsupported declared view (raw value kept, not accepted)",
    STATUS_INVALID: "invalid prediction (non-finite, out of range or out of frame; nulled)",
    STATUS_MISSING: "missing (model returned no value for this landmark)",
    STATUS_NO_DETECTION: "no detection in this frame",
    STATUS_NOT_PROCESSED: "frame not processed by the model",
    STATUS_IDENTITY_UNRELIABLE: "animal not reliably identified in this frame (raw value kept, not accepted; unknown, not inactivity)",
    STATUS_OUTSIDE_ANIMAL: "point outside the tracked animal (raw value kept, not accepted)",
}

# Exploratory classes derived from the RAW prediction, independent of the camera view. The pipeline status of a cell in an unsupported view is always
# "unsupported_view" (so low-confidence points cannot be told apart from strong ones by status alone); these classes keep that information.
RAW_ABOVE, RAW_BELOW = "raw_at_or_above_threshold", "raw_below_threshold"
RAW_ORDER = (RAW_ABOVE, RAW_BELOW, STATUS_INVALID, STATUS_MISSING, STATUS_NO_DETECTION, STATUS_NOT_PROCESSED)
RAW_TEXT = {
    RAW_ABOVE: "raw confidence at/above the threshold (valid only if the view is supported)",
    RAW_BELOW: "raw confidence below the threshold",
    STATUS_INVALID: STATUS_TEXT[STATUS_INVALID], STATUS_MISSING: STATUS_TEXT[STATUS_MISSING],
    STATUS_NO_DETECTION: STATUS_TEXT[STATUS_NO_DETECTION], STATUS_NOT_PROCESSED: STATUS_TEXT[STATUS_NOT_PROCESSED],
}  # fmt: skip

VIEW_UNSUPPORTED_NOTE = ("The declared camera view is not a supported view (v0.1 supports a fixed camera looking straight down). Every keypoint is therefore "
                         "marked not valid by design. This is a property of your setup, NOT a low-confidence or failed detection. The raw predictions are "
                         "shown for exploration only: they are not valid measurements and nothing here may be read as scientifically valid.")
RAW_COVERAGE_NOTE = ("Raw detection coverage: how often the model returned a coordinate at all. Independent of confidence and of the camera view.")
THRESHOLD_COVERAGE_NOTE = ("Confidence-threshold coverage: how many returned points have a raw confidence at/above the pipeline threshold. The threshold is never "
                           "lowered; the statistic does not depend on the camera view and, in an unsupported view, is exploratory only.")
ELIGIBILITY_NOTE = ("Supported-view eligibility: whether the declared setup is one for which keypoints may be marked valid. It is a yes/no property of the "
                    "declared view, set by you, not an image-based check and not a model score.")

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

    @property
    def view_supported(self) -> bool:
        return bool(self.metadata["camera_view"]["supported"])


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


def raw_class(row: dict, threshold: float) -> str:
    """View-independent class of one (frame, landmark) cell. Uses only the raw prediction; the threshold is the pipeline threshold, never lowered."""
    if row["status"] in (STATUS_OK, STATUS_LOW_CONFIDENCE, STATUS_UNSUPPORTED_VIEW) and row["confidence"] is not None:
        return RAW_ABOVE if row["confidence"] >= threshold else RAW_BELOW
    return row["status"]


def raw_class_counts(run: RunData, lm: str | None = None, threshold: float | None = None) -> dict[str, int]:
    th = run.pipeline_threshold if threshold is None else threshold
    rows = run.pose if lm is None else [r for r in run.pose if r["landmark"] == lm]
    c = {k: 0 for k in RAW_ORDER}
    for r in rows:
        c[raw_class(r, th)] += 1
    return c


def coverage_table(run: RunData) -> list[dict]:
    """Per landmark: the separate measures. ``coverage`` (= accepted/all, the old key) is the VALID share; it is 0 in an unsupported view by design,
    which is why ``raw_coverage`` and ``threshold_coverage`` are reported next to it. None of them is accuracy."""
    out = []
    for lm in run.landmarks:
        c = status_counts(run, lm)
        rc = raw_class_counts(run, lm)
        raw = rc[RAW_ABOVE] + rc[RAW_BELOW]
        n = run.n_frames
        out.append({"landmark": lm, "frames": n, "accepted": c[STATUS_OK], "coverage": c[STATUS_OK] / n if n else None,
                    "raw": raw, "raw_coverage": raw / n if n else None, "at_or_above": rc[RAW_ABOVE], "threshold_coverage": rc[RAW_ABOVE] / n if n else None,
                    **{f"n_{k}": v for k, v in c.items()}})  # fmt: skip
    return out


def _is_tail(name: str) -> bool:
    return str(name).startswith("tail")


def denominators(run: RunData) -> dict:
    """Explicit denominators for the coverage numbers, so a percentage can never be read against the wrong base.
    ``cells`` = frames x landmarks (every landmark of the model, tail landmarks included); the body-only variant excludes tail landmarks."""
    lms = list(run.landmarks)
    body = [lm for lm in lms if not _is_tail(lm)]
    n = run.n_frames
    raw_all = raw_body = 0
    for r in run.pose:
        if r["x_px"] is not None and r["confidence"] is not None:
            raw_all += 1
            if not _is_tail(r["landmark"]):
                raw_body += 1
    return {"frames": n, "landmarks": len(lms), "tail_landmarks": len(lms) - len(body), "cells": n * len(lms), "body_cells": n * len(body),
            "raw_cells": raw_all, "raw_body_cells": raw_body,
            "fraction_of_cells": (raw_all / (n * len(lms)) if n and lms else None),
            "fraction_of_body_cells": (raw_body / (n * len(body)) if n and body else None)}


def measures(run: RunData) -> dict:
    """The four things that must never be conflated, computed from the exported rows (so older run folders work too)."""
    th = run.pipeline_threshold
    rc = raw_class_counts(run)
    cells = len(run.pose)
    raw_cells = rc[RAW_ABOVE] + rc[RAW_BELOW]
    per_frame: dict[int, list[int]] = {}
    for r in run.pose:
        f = per_frame.setdefault(r["frame_index"], [0, 0, 0])
        if r["x_px"] is not None and r["confidence"] is not None:
            f[0] += 1
            f[1] += 1 if r["confidence"] >= th else 0
        f[2] += 1 if r["valid"] else 0
    n = run.n_frames
    frames_raw = sum(1 for f in per_frame.values() if f[0])
    frames_hi = sum(1 for f in per_frame.values() if f[1])
    frames_valid = sum(1 for f in per_frame.values() if f[2])
    frac = lambda a, b: (a / b if b else None)  # noqa: E731
    supported = run.view_supported
    ev = evaluation_view(run)
    return {
        "threshold": th, "frames": n, "cells": cells,
        "raw": {"cells": raw_cells, "fraction_of_cells": frac(raw_cells, cells), "frames_with_any": frames_raw, "fraction_of_frames": frac(frames_raw, n)},
        "threshold_coverage": {"threshold": th, "cells": rc[RAW_ABOVE], "fraction_of_cells": frac(rc[RAW_ABOVE], cells),
                               "fraction_of_raw_cells": frac(rc[RAW_ABOVE], raw_cells), "frames_with_any": frames_hi, "fraction_of_frames": frac(frames_hi, n),
                               "exploratory": not supported},  # fmt: skip
        "view": {"declared": run.metadata["camera_view"]["declared"], "supported": supported, "eligible_for_valid_keypoints": supported,
                 "text": "supported (fixed camera, straight down): keypoints can be marked valid" if supported else VIEW_UNSUPPORTED_NOTE},
        "accepted": {"cells": sum(1 for r in run.pose if r["valid"]), "frames_with_any": frames_valid, "fraction_of_frames": frac(frames_valid, n),
                     "meaning": "valid=true: eligible view AND raw confidence at/above the threshold"},  # fmt: skip
        "accuracy": {"status": ev["status"], "validated": ev["status"] not in ("NOT_EVALUATED",) and ev["loaded"]},
    }


def observation_totals(run: RunData) -> dict:
    c = status_counts(run)
    total = sum(c.values())
    return {"cells": total, "counts": c, "fractions": {k: (v / total if total else None) for k, v in c.items()}}


def raw_observation_totals(run: RunData) -> dict:
    c = raw_class_counts(run)
    total = sum(c.values())
    return {"cells": total, "counts": c, "fractions": {k: (v / total if total else None) for k, v in c.items()}}


def best_frame(run: RunData) -> dict | None:
    """The pre-rendered best frame (chosen by raw confidence at run time, independent-sample frames excluded) or None."""
    j = run.run_dir / "best_frame.json"
    if not j.is_file():
        return None
    info = json.loads(j.read_text())
    if info.get("frame_index") is None:
        return None
    raw, ov = run.run_dir / "best_frame_raw.png", run.run_dir / "best_frame_overlay.png"
    return {**info, "raw": raw if raw.is_file() else None, "overlay": ov if ov.is_file() else None}


def technical(run: RunData) -> dict:
    """Timings, throughput, hardware and the captured model-library log (all as recorded at run time; missing = recorded as not available)."""
    pr = run.metadata.get("processing", {})
    log_path = run.run_dir / "inference_log.txt"
    return {"timings": pr.get("timings"), "throughput": pr.get("throughput"), "hardware": pr.get("hardware"), "inference_log": pr.get("inference_log"),
            "log_text": log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else None,
            "notebook_gpu": (run.provenance or {}).get("gpu")}  # fmt: skip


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

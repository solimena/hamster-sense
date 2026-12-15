"""Pipeline: VideoReader -> quality -> PoseEstimator -> exports/overlay (docs/ARCHITECTURE.md)."""

from __future__ import annotations

import platform
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

import hamstersense
from hamstersense.io.video import VideoReader
from hamstersense.pose.protocol import PoseEstimator
from hamstersense.quality.checks import QualityConfig, assess_frame
from hamstersense.report.exports import (
    build_pose_rows,
    detection_summary,
    write_json,
    write_pose_csv,
    write_quality_csv,
)
from hamstersense.report.overlay import select_review_frames, write_annotated_outputs
from hamstersense.schema import (
    DECLARABLE_VIEWS,
    LIMITATIONS,
    Q_UNKNOWN,
    SCHEMA_VERSION,
    SUPPORTED_VIEWS,
)

DEFAULT_CONFIDENCE_THRESHOLD = 0.5  # experimental placeholder; choose on tuning clips only (docs/VALIDATION.md)


def _pkg_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def run_pipeline(
    video_path: str | Path,
    out_dir: str | Path,
    adapter: PoseEstimator,
    camera_view: str = "unknown",
    session_id: str | None = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    quality_config: QualityConfig | None = None,
    review_frames_n: int = 20,
    seed: int | None = None,
    extra_config: dict | None = None,
) -> dict:
    if camera_view not in DECLARABLE_VIEWS:
        raise ValueError(f"camera_view must be one of {DECLARABLE_VIEWS}")
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be within [0, 1]")
    started = datetime.now(timezone.utc)
    quality_config = quality_config or QualityConfig()
    video = VideoReader(video_path)  # raises VideoError for invalid input; nothing is written
    session_id = session_id or f"session-{video.sha256[:12]}"
    out = Path(out_dir)

    # Quality pass
    qrows = []
    for fr in video.frames():
        q = assess_frame(fr.image, camera_view, quality_config)
        qrows.append({"schema_version": SCHEMA_VERSION, "session_id": session_id,
                      "frame_index": fr.index, "timestamp_s": fr.timestamp_s, **q})  # fmt: skip

    # Pose pass (adapter may raise AdapterUnavailable; nothing is written then)
    model = adapter.info()
    predictions = list(adapter.predict(video))
    model = adapter.info()  # re-read: adapters may record upstream API details during predict()
    rows = build_pose_rows(session_id, video.info.timestamps_s, predictions, model, camera_view, confidence_threshold,
                          frame_size=(video.info.width, video.info.height))

    out.mkdir(parents=True, exist_ok=True)
    write_pose_csv(out / "pose.csv", rows)
    write_quality_csv(out / "quality_frames.csv", qrows)
    review = select_review_frames(rows, video.info.frame_count_decoded, review_frames_n)
    write_annotated_outputs(video, rows, out / "annotated.mp4", out / "review_frames", review, session_id)
    with open(out / "review_frames" / "index.csv", "w") as f:
        f.write("frame_index,reason,sample_kind\n")
        for i, why in review.items():
            f.write(f"{i},{why},model_informed\n")

    n_frames = video.info.frame_count_decoded
    status_counts = Counter(r["status"] for r in rows)
    per_lm: dict[str, dict] = {}
    for lm in model.native_landmarks:
        lr = [r for r in rows if r["landmark"] == lm]
        per_lm[lm] = {
            "valid_frames": sum(r["valid"] for r in lr),
            "valid_fraction": round(sum(r["valid"] for r in lr) / n_frames, 4),
            "status_counts": dict(sorted(Counter(r["status"] for r in lr).items())),
        }
    check_names = ("blur", "light", "camera_movement", "occlusion", "out_of_frame", "view")
    check_counts = {c: dict(sorted(Counter(q[c] for q in qrows).items())) for c in check_names}
    not_implemented = [c for c in check_names if set(check_counts[c]) == {Q_UNKNOWN}]
    finished = datetime.now(timezone.utc)

    quality_summary = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "frames": n_frames,
        "frame_checks": check_counts,
        "checks_unknown_or_not_implemented": not_implemented,
        "quality_thresholds": quality_config.to_dict(),
        "pose_status_counts": dict(sorted(status_counts.items())),
        "detection_summary": detection_summary(rows, n_frames),
        "per_landmark": per_lm,
        "metrics": {
            "physical_units": "unavailable: spatial calibration absent",
            "kinematics_activity_posture": "not computed in v0.1",
            "health_or_pain_inference": "never computed",
        },
        "note": "valid_fraction counts accepted raw predictions only; unknown/missing is not inactivity.",
        "warnings": list(video.info.warnings)
        + (["declared camera view is not a supported view: pose rows kept raw, valid=false"]
           if camera_view not in SUPPORTED_VIEWS else []),
    }  # fmt: skip
    write_json(out / "quality_summary.json", quality_summary)

    meta = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "source": {"file_name": Path(video_path).name, "sha256": video.sha256,
                   "size_bytes": Path(video_path).stat().st_size},  # fmt: skip
        "camera_view": {"declared": camera_view, "supported": camera_view in SUPPORTED_VIEWS,
                        "inferred_from_pixels": False},  # fmt: skip
        "video": video.info.to_dict(),
        "calibration": None,
        "calibration_note": "absent: no physical units or calibrated metrics are produced",
        "model": model.to_dict(),
        "landmark_mapping": "none applied in exports; native landmarks only (mapping used by the evaluator only)",
        "software": {
            "hamstersense": hamstersense.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "deeplabcut": _pkg_version("deeplabcut"),
        },
        "config": {
            "confidence_threshold": confidence_threshold,
            "confidence_threshold_status": "experimental; raw model score, not a calibrated probability",
            "review_frames_n": review_frames_n,
            "quality": quality_config.to_dict(),
            **(extra_config or {}),
        },
        "random_seed": seed,
        "processing": {"started_utc": started.isoformat(), "finished_utc": finished.isoformat()},
        "outputs": ["pose.csv", "quality_frames.csv", "quality_summary.json", "annotated.mp4",
                    "review_frames/ (raw + overlay PNG, index.csv)", "metadata.json"],  # fmt: skip
        "limitations": LIMITATIONS,
    }
    write_json(out / "metadata.json", meta)
    return meta

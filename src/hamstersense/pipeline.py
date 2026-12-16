"""Pipeline: VideoReader -> quality -> PoseEstimator -> exports/overlay (docs/ARCHITECTURE.md)."""

from __future__ import annotations

import hashlib
import platform
import time
import json
from typing import Callable
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

import cv2
import numpy as np

import hamstersense
from hamstersense.io.video import VideoReader
from hamstersense.pose.protocol import PoseEstimator
from hamstersense.tracking import require_reliable
from hamstersense.quality.checks import QualityConfig, assess_frame
from hamstersense.report.exports import (
    build_pose_rows,
    detection_summary,
    write_json,
    write_pose_csv,
    write_quality_csv,
)
from hamstersense.report.overlay import select_best_frame, select_review_frames, write_annotated_outputs
from hamstersense.runtime_info import hardware_info, throughput
from hamstersense.validation.sampling import read_sample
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
    independent_sample: str | Path | None = None,
    reveal_independent_overlays: bool = False,
    progress: Callable[[str, float], None] | None = None,
    identity=None,
) -> dict:
    """Run the pipeline. ``progress(stage, fraction)`` is an optional callback for UIs.

    ``independent_sample``: declared sample JSON (sampling.py). Its frames are excluded from the
    model-informed review frames and, unless ``reveal_independent_overlays``, drawn without keypoints in
    annotated.mp4, so predictions are not shown on frames that will serve as independent reference.
    """
    def tick(stage: str, frac: float) -> None:
        if progress is not None:
            progress(stage, frac)

    if camera_view not in DECLARABLE_VIEWS:
        raise ValueError(f"camera_view must be one of {DECLARABLE_VIEWS}")
    if identity is not None:  # detection-first gate: anatomical analysis never starts without a reliable animal track
        pass
    if identity is not None:
        require_reliable(identity)
    if not 0.0 <= confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold must be within [0, 1]")
    started = datetime.now(timezone.utc)
    t_start = time.perf_counter()
    quality_config = quality_config or QualityConfig()
    tick("reading and validating the video", 0.02)
    video = VideoReader(video_path)  # raises VideoError for invalid input; nothing is written
    session_id = session_id or f"session-{video.sha256[:12]}"
    out = Path(out_dir)
    sample = None
    independent_frames: frozenset = frozenset()
    if independent_sample is not None:
        sample = read_sample(independent_sample)
        if sample["source_sha256"] != video.sha256 or sample["session_id"] != session_id:
            raise ValueError("independent sample does not belong to this clip/session (hash or session id differs)")
        if sample["n_frames_total"] != video.info.frame_count_decoded:
            raise ValueError("independent sample frame count differs from the decoded video")
        independent_frames = frozenset(sample["frame_indices"])

    # Quality pass
    t_q0 = time.perf_counter()
    tick("checking frame quality", 0.08)
    qrows = []
    n_total = video.info.frame_count_decoded
    for fr in video.frames():
        if fr.index % 25 == 0:
            tick("checking frame quality", 0.08 + 0.17 * fr.index / max(1, n_total))
        q = assess_frame(fr.image, camera_view, quality_config)
        qrows.append({"schema_version": SCHEMA_VERSION, "session_id": session_id,
                      "frame_index": fr.index, "timestamp_s": fr.timestamp_s, **q})  # fmt: skip

    t_q1 = time.perf_counter()
    # Pose pass (adapter may raise AdapterUnavailable; nothing is written then)
    model = adapter.info()
    tick("running pose inference (no frame-level progress is available from the model)", 0.30)
    predictions = list(adapter.predict(video))
    t_inf1 = time.perf_counter()
    tick("writing exports", 0.75)
    model = adapter.info()  # re-read: adapters may record upstream API details during predict()
    rows = build_pose_rows(session_id, video.info.timestamps_s, predictions, model, camera_view, confidence_threshold,
                          frame_size=(video.info.width, video.info.height), identity=identity)

    out.mkdir(parents=True, exist_ok=True)
    write_pose_csv(out / "pose.csv", rows)
    write_quality_csv(out / "quality_frames.csv", qrows)
    view_ok = camera_view in SUPPORTED_VIEWS
    review = select_review_frames(rows, video.info.frame_count_decoded, review_frames_n, exclude=independent_frames, threshold=confidence_threshold,
                                   view_supported=view_ok)
    best = select_best_frame(rows, video.info.frame_count_decoded, exclude=independent_frames, threshold=confidence_threshold)
    tick("rendering annotated video and review frames", 0.82)
    blind = frozenset() if reveal_independent_overlays else independent_frames
    t_r0 = time.perf_counter()
    write_annotated_outputs(video, rows, out / "annotated.mp4", out / "review_frames", review, session_id, blind, threshold=confidence_threshold,
                            best_frame=None if best is None else best["frame_index"], view_supported=view_ok)  # fmt: skip
    t_r1 = time.perf_counter()
    write_json(out / "best_frame.json", best if best is not None else {"frame_index": None, "reason": "no raw keypoint in any eligible frame"})
    # Raw log/warnings the model library produced while predicting (adapters may offer ``captured_output()``); kept out of the main views.
    diag = adapter.captured_output() if callable(getattr(adapter, "captured_output", None)) else None
    log_info = {"file": None, "chars": 0, "truncated": False, "n_warnings": 0, "captured": False}
    if diag and diag.get("log_text"):
        (out / "inference_log.txt").write_text(diag["log_text"], encoding="utf-8")
        log_info = {"file": "inference_log.txt", "chars": len(diag["log_text"]), "truncated": bool(diag.get("truncated")),
                    "n_warnings": int(diag.get("n_warnings", 0)), "captured": True, "note": diag.get("note")}  # fmt: skip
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
            "raw_frames": sum(r["x_px"] is not None for r in lr),
            "raw_fraction": round(sum(r["x_px"] is not None for r in lr) / n_frames, 4),
            "raw_at_or_above_threshold_frames": sum(r["x_px"] is not None and r["confidence"] >= confidence_threshold for r in lr),
            "status_counts": dict(sorted(Counter(r["status"] for r in lr).items())),
        }
    check_names = ("blur", "light", "camera_movement", "occlusion", "out_of_frame", "view")
    check_counts = {c: dict(sorted(Counter(q[c] for q in qrows).items())) for c in check_names}
    not_implemented = [c for c in check_names if set(check_counts[c]) == {Q_UNKNOWN}]
    finished = datetime.now(timezone.utc)
    t_end = time.perf_counter()
    timings = {"quality_pass_s": round(t_q1 - t_q0, 3), "inference_s": round(t_inf1 - t_q1, 3), "render_s": round(t_r1 - t_r0, 3), "total_s": round(t_end - t_start, 3),
               "note": "measured wall-clock seconds; inference includes model loading and any first-use weight download; the model library's own "
                       "per-stage times (detector, pose) are only available in the captured log, if it printed them"}  # fmt: skip

    quality_summary = {
        "schema_version": SCHEMA_VERSION,
        "session_id": session_id,
        "frames": n_frames,
        "frame_checks": check_counts,
        "checks_unknown_or_not_implemented": not_implemented,
        "quality_thresholds": quality_config.to_dict(),
        "pose_status_counts": dict(sorted(status_counts.items())),
        "detection_summary": detection_summary(rows, n_frames, view_supported=view_ok, threshold=confidence_threshold),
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
        "identity": None if identity is None else {
            "gate": require_reliable(identity).to_dict(), "prompts": [p.__dict__ for p in identity.prompts], "backend": identity.backend,
            "provenance": identity.provenance, "note": "animal identification gate; frames outside the TRACKED state carry status identity_not_established"},
        "independent_sample": (
            None if sample is None else {
                "sha256": hashlib.sha256(Path(independent_sample).read_bytes()).hexdigest(),
                "n": sample["n"], "seed": sample["seed"], "created_utc": sample["created_utc"],
                "frames_excluded_from_model_informed_review": True,
                "keypoints_hidden_in_annotated_video": not reveal_independent_overlays,
            }),  # fmt: skip
        "random_seed": seed,
        "processing": {"started_utc": started.isoformat(), "finished_utc": finished.isoformat(), "timings": timings,
                       "throughput": throughput(n_frames, video.info.width, video.info.height, timings["inference_s"], timings["total_s"]),
                       "hardware": hardware_info((model.details or {}).get("device")), "inference_log": log_info},  # fmt: skip
        "outputs": ["pose.csv", "quality_frames.csv", "quality_summary.json", "annotated.mp4",
                    "review_frames/ (raw + overlay PNG, index.csv)", "best_frame.json", "best_frame_raw.png / best_frame_overlay.png (if any raw keypoint)",
                    "inference_log.txt (if the adapter captured one)", "metadata.json"],  # fmt: skip
        "limitations": LIMITATIONS,
    }
    write_json(out / "metadata.json", meta)
    tick("done", 1.0)
    return meta

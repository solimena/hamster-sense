import csv
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from hamstersense.io.video import VideoError
from hamstersense.pipeline import run_pipeline
from hamstersense.pose.protocol import AdapterUnavailable, FramePrediction, PoseEstimator
from hamstersense.pose.synthetic import (
    SYNTHETIC_LANDMARKS,
    SyntheticAdapter,
    SyntheticSpec,
    truth_landmarks,
)
from hamstersense.report.exports import read_pose_csv
from hamstersense.schema import POSE_COLUMNS, SCHEMA_VERSION


@pytest.fixture(scope="module")
def run_out(synth_clip, tmp_path_factory):
    out = tmp_path_factory.mktemp("run")
    meta = run_pipeline(synth_clip, out, SyntheticAdapter(), camera_view="top_down_fixed",
                        session_id="s1", seed=0)  # fmt: skip
    return out, meta


def test_adapter_satisfies_protocol():
    assert isinstance(SyntheticAdapter(), PoseEstimator)


def test_exports_exist_and_are_versioned(run_out):
    out, meta = run_out
    for f in ("pose.csv", "quality_frames.csv", "quality_summary.json", "metadata.json", "annotated.mp4"):
        assert (out / f).is_file()
    assert meta["schema_version"] == SCHEMA_VERSION
    rows = read_pose_csv(out / "pose.csv")
    assert list(rows[0]) == POSE_COLUMNS or set(POSE_COLUMNS) <= set(rows[0])
    assert len(rows) == 90 * len(SYNTHETIC_LANDMARKS)
    assert {r["schema_version"] for r in rows} == {SCHEMA_VERSION}
    for name in ("metadata.json", "quality_summary.json"):
        assert json.loads((out / name).read_text())["schema_version"] == SCHEMA_VERSION


def test_timestamps_and_coordinates_consistent(run_out, synth_clip):
    out, meta = run_out
    rows = read_pose_csv(out / "pose.csv")
    ts = sorted({(r["frame_index"], r["timestamp_s"]) for r in rows})
    assert [i for i, _ in ts] == list(range(90))
    assert np.allclose([t for _, t in ts], np.arange(90) / 30, atol=1e-3)
    q = list(csv.DictReader(open(out / "quality_frames.csv")))
    assert [float(r["timestamp_s"]) for r in q] == pytest.approx([t for _, t in ts], abs=1e-6)
    w, h = meta["video"]["width_px"], meta["video"]["height_px"]
    for r in rows:
        if r["x_px"] is not None:
            assert 0 <= r["x_px"] < w and 0 <= r["y_px"] < h
    # predictions track ground truth within injected noise (sanity of coordinate frame)
    spec = SyntheticSpec()
    errs = [np.hypot(r["x_px"] - truth_landmarks(spec, r["frame_index"])[r["landmark"]][0],
                     r["y_px"] - truth_landmarks(spec, r["frame_index"])[r["landmark"]][1])
            for r in rows if r["x_px"] is not None]  # fmt: skip
    assert max(errs) < 6 * spec.noise_px


def test_missing_low_conf_and_no_detection_preserved(run_out):
    out, _ = run_out
    rows = read_pose_csv(out / "pose.csv")
    at = {(r["frame_index"], r["landmark"]): r for r in rows}
    occ = at[(35, "snout")]
    assert occ["status"] == "missing" and occ["x_px"] is None and occ["confidence"] is None and not occ["valid"]
    nod = at[(52, "snout")]
    assert nod["status"] == "no_detection" and nod["x_px"] is None and not nod["valid"]
    low = at[(65, "right_ear_base")]
    assert low["status"] == "low_confidence" and low["x_px"] is not None and not low["valid"]  # raw retained
    assert at[(65, "left_ear_base")]["valid"]
    assert at[(0, "snout")]["valid"] and at[(0, "snout")]["status"] == "ok"


def test_no_fabricated_metrics_and_unknown_checks(run_out):
    out, meta = run_out
    qs = json.loads((out / "quality_summary.json").read_text())
    assert set(qs["checks_unknown_or_not_implemented"]) == {"camera_movement", "occlusion", "out_of_frame"}
    assert qs["metrics"]["physical_units"].startswith("unavailable")
    assert meta["calibration"] is None
    text = (out / "metadata.json").read_text() + (out / "quality_summary.json").read_text()
    for banned in ("speed", "distance_m", "health_score", "pain_score", "activity_fraction"):
        assert banned not in text.replace("health_or_pain_inference", "")
    assert meta["model"]["is_scientific_inference"] is False
    assert meta["model"]["revision"] == "unrecorded"


def test_overlay_marks_keypoints_visibly(run_out, synth_clip):
    out, _ = run_out
    cap = cv2.VideoCapture(str(out / "annotated.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    ok, ann = cap.read()
    cap.release()
    assert ok
    raw = cv2.imread(str(out / "review_frames" / "frame_000000_raw.png"))
    over = cv2.imread(str(out / "review_frames" / "frame_000000_overlay.png"))
    row = next(r for r in read_pose_csv(out / "pose.csv") if r["frame_index"] == 0 and r["landmark"] == "snout")
    x, y = int(round(row["x_px"])), int(round(row["y_px"]))
    # overlay pixel at the keypoint is green and differs from the raw pixel
    assert tuple(over[y, x]) == (0, 255, 0) and tuple(raw[y, x]) != (0, 255, 0)
    # annotated video frame (lossy codec) shows green dominance at the same location
    b, g, r = (int(v) for v in ann[y, x])
    assert g > 150 and g > r + 60 and g > b + 60


def test_review_frames_cover_difficult_and_spread(run_out):
    out, _ = run_out
    idx = list(csv.DictReader(open(out / "review_frames" / "index.csv")))
    assert len(idx) == 20 and len({r["frame_index"] for r in idx}) == 20
    reasons = {r["reason"] for r in idx}
    assert "difficult_low_valid_coverage" in reasons and "evenly_spaced" in reasons
    assert all(30 <= int(r["frame_index"]) < 40 or 50 <= int(r["frame_index"]) < 55
               for r in idx if r["reason"] == "difficult_low_valid_coverage")  # fmt: skip
    for r in idx:
        assert (out / "review_frames" / f"frame_{int(r['frame_index']):06d}_raw.png").is_file()


def test_deterministic_outputs(synth_clip, tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        run_pipeline(synth_clip, d, SyntheticAdapter(), camera_view="top_down_fixed", session_id="s1", seed=0)
    for f in ("pose.csv", "quality_frames.csv", "quality_summary.json"):
        assert (a / f).read_bytes() == (b / f).read_bytes()


def test_unsupported_view_keeps_raw_but_marks_invalid(synth_clip, tmp_path):
    meta = run_pipeline(synth_clip, tmp_path, SyntheticAdapter(), camera_view="handheld", session_id="h")
    rows = read_pose_csv(tmp_path / "pose.csv")
    assert not any(r["valid"] for r in rows)
    r0 = next(r for r in rows if r["frame_index"] == 0 and r["landmark"] == "snout")
    assert r0["status"] == "unsupported_view" and r0["x_px"] is not None
    assert meta["camera_view"]["supported"] is False
    assert any("not a supported view" in w for w in json.loads((tmp_path / "quality_summary.json").read_text())["warnings"])


class _Empty:
    def info(self):
        return SyntheticAdapter().info()

    def predict(self, video):
        return [FramePrediction(i, False, {}) for i in range(video.info.frame_count_decoded)]


def test_no_detections_whole_clip(synth_clip, tmp_path):
    run_pipeline(synth_clip, tmp_path, _Empty(), camera_view="top_down_fixed", session_id="e")
    rows = read_pose_csv(tmp_path / "pose.csv")
    assert {r["status"] for r in rows} == {"no_detection"} and not any(r["valid"] for r in rows)
    qs = json.loads((tmp_path / "quality_summary.json").read_text())
    assert all(v["valid_fraction"] == 0 for v in qs["per_landmark"].values())


class _Partial(_Empty):
    def predict(self, video):
        return []  # frames absent from model output


def test_frames_not_processed_are_unknown(synth_clip, tmp_path):
    run_pipeline(synth_clip, tmp_path, _Partial(), camera_view="top_down_fixed", session_id="p")
    assert {r["status"] for r in read_pose_csv(tmp_path / "pose.csv")} == {"not_processed"}


def test_invalid_video_writes_nothing(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 50)
    out = tmp_path / "out"
    with pytest.raises(VideoError):
        run_pipeline(bad, out, SyntheticAdapter())
    assert not out.exists()


def test_synthetic_adapter_refuses_arbitrary_video(synth_clip, tmp_path):
    import shutil

    other = tmp_path / "other.mp4"
    shutil.copy(synth_clip, other)  # no sidecar
    with pytest.raises(AdapterUnavailable, match="sidecar"):
        run_pipeline(other, tmp_path / "o", SyntheticAdapter())
    assert not (tmp_path / "o").exists()


def test_bad_arguments(synth_clip, tmp_path):
    with pytest.raises(ValueError):
        run_pipeline(synth_clip, tmp_path, SyntheticAdapter(), camera_view="sideways")
    with pytest.raises(ValueError):
        run_pipeline(synth_clip, tmp_path, SyntheticAdapter(), confidence_threshold=1.5)

import json
import math

import pytest

from hamstersense.io.video import VideoReader
from hamstersense.pose.protocol import FramePrediction, RawKeypoint
from hamstersense.report.exports import build_pose_rows, detection_summary, read_pose_csv, write_pose_csv
from hamstersense.validation.mapping import MAPPINGS, load_mapping
from hamstersense.validation.sampling import declare_sample, draw_frames, read_sample
from evalkit import MODEL, write_mapping


# ---------------------------------------------------------------- declared samples
def test_draw_frames_is_deterministic_stratified_and_model_independent():
    a, b = draw_frames(90, 20, 7), draw_frames(90, 20, 7)
    assert a == b and len(set(a)) == 20 and a == sorted(a)
    assert draw_frames(90, 20, 8) != a
    assert max(a) < 90 and min(a) >= 0
    with pytest.raises(ValueError):
        draw_frames(10, 11, 0)
    with pytest.raises(ValueError):
        draw_frames(10, 0, 0)


def test_one_frame_per_segment():
    import numpy as np

    f = draw_frames(100, 10, 3)
    for k, seg in enumerate(np.array_split(np.arange(100), 10)):
        assert f[k] in set(seg.tolist())


def test_declare_and_read_sample(synth_clip, tmp_path):
    v = VideoReader(synth_clip)
    d = declare_sample(v, None, 10, 5)
    assert d["source_sha256"] == v.sha256 and d["session_id"] == f"session-{v.sha256[:12]}"
    assert d["model_independent"] is True and len(d["frame_indices"]) == 10
    p = tmp_path / "s.json"
    p.write_text(json.dumps(d))
    assert read_sample(p)["frame_indices"] == d["frame_indices"]
    for mut, msg in [({"kind": "x"}, "not a declared sample"), ({"source_sha256": "zz"}, "invalid source_sha256"),
                     ({"frame_indices": [1, 1]}, "duplicate"), ({"frame_indices": [999]}, "invalid"),
                     ({"model_independent": False}, "not marked model-independent")]:  # fmt: skip
        p.write_text(json.dumps({**d, **mut}))
        with pytest.raises(ValueError, match=msg):
            read_sample(p)


# ---------------------------------------------------------------- mapping
def test_builtin_dlc_mapping_is_unconfirmed_and_cannot_self_confirm():
    m = MAPPINGS["dlc-topviewmouse"]
    assert m["confirmed"] is False and m["status"].startswith("proposed_unconfirmed")
    assert m["map"]["left_ear_base"] == "left_ear" and m["map"]["snout"] == "nose"
    assert load_mapping("dlc-topviewmouse")["confirmed"] is False


def test_mapping_file_validation(tmp_path):
    assert load_mapping(write_mapping(tmp_path))["confirmed"] is True
    p = tmp_path / "m.json"
    good = json.loads((tmp_path / "mapping_True.json").read_text())
    for mut, msg in [({"confirmed_by": ""}, "sign-off"), ({"confirmed": "yes"}, "boolean"),
                     ({"map": {"snout": "nose"}}, "exactly")]:  # fmt: skip
        p.write_text(json.dumps({**good, **mut}))
        with pytest.raises(ValueError, match=msg):
            load_mapping(str(p))
    with pytest.raises(ValueError, match="unknown mapping"):
        load_mapping(str(tmp_path / "missing.json"))


# ---------------------------------------------------------------- strict exports
def _rows(kp, frame_size=(100, 100), view="top_down_fixed"):
    pred = [FramePrediction(0, True, {"snout": kp})]
    return build_pose_rows("s", [0.0], pred, MODEL, view, 0.5, frame_size)


@pytest.mark.parametrize("kp", [
    RawKeypoint(float("nan"), 1.0, 0.9), RawKeypoint(1.0, float("inf"), 0.9), RawKeypoint(1.0, 1.0, 1.5),
    RawKeypoint(1.0, 1.0, -0.1), RawKeypoint(1.0, 1.0, float("nan")), RawKeypoint(-3.0, 1.0, 0.9),
    RawKeypoint(1.0, 100.0, 0.9),
])  # fmt: skip
def test_unrepresentable_predictions_become_invalid_with_nulls(kp):
    r = next(r for r in _rows(kp) if r["landmark"] == "snout")
    assert r["status"] == "invalid_prediction" and r["x_px"] is None and r["confidence"] is None and not r["valid"]


def test_valid_low_conf_and_boundary_values():
    assert next(r for r in _rows(RawKeypoint(0.0, 99.9, 1.0)) if r["landmark"] == "snout")["valid"]
    assert next(r for r in _rows(RawKeypoint(5, 5, 0.2)) if r["landmark"] == "snout")["status"] == "low_confidence"


def test_pose_csv_roundtrip_and_strict_reader(tmp_path):
    rows = _rows(RawKeypoint(5.0, 6.0, 0.9))
    p = tmp_path / "pose.csv"
    write_pose_csv(p, rows)
    back = read_pose_csv(p, frame_size=(100, 100))
    assert len(back) == len(rows) and next(r for r in back if r["landmark"] == "snout")["valid"]
    assert math.isfinite(back[0]["timestamp_s"])


def test_detection_summary_outcomes():
    n = 4

    def rows_for(status_by_frame):
        out = []
        for f, st in enumerate(status_by_frame):
            out.append({"frame_index": f, "status": st, "valid": st == "ok"})
        return out

    zero = detection_summary(rows_for(["no_detection"] * n), n)
    assert zero["outcome"] == "zero_detections" and zero["frames_no_detection"] == n
    assert zero["frames_with_any_raw_keypoint"] == 0 and "valid outcome" in zero["note"]
    none_acc = detection_summary(rows_for(["low_confidence"] * n), n)
    assert none_acc["outcome"] == "detections_present_none_accepted" and none_acc["accepted_keypoints_total"] == 0
    some = detection_summary(rows_for(["ok", "missing", "no_detection", "not_processed"]), n)
    assert some["outcome"] == "accepted_keypoints_present" and some["frames_with_accepted_keypoint"] == 1
    assert some["frames_not_processed"] == 1
    assert detection_summary(rows_for(["missing"] * n), n)["outcome"] == "zero_detections"

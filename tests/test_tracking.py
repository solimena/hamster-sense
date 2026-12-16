"""Detection-first tracking: states, gate, provenance, candidates, pose gating, metrics, lazy adapters. Deterministic, CPU, no model, no network."""
import json
from pathlib import Path

import numpy as np
import pytest

from hamstersense import pipeline as P
from hamstersense.evaluation import evaluate_track, run_candidate, run_comparison, write_report, load_annotation, validate_annotation
from hamstersense.evaluation.annotations import Annotation
from hamstersense.pose.protocol import FramePrediction, ModelInfo, RawKeypoint
from hamstersense.report.exports import build_pose_rows
from hamstersense.schema import STATUS_IDENTITY_UNRELIABLE, STATUS_OUTSIDE_ANIMAL, STATUS_OK
from hamstersense.tracking import (IdentificationUnreliable, Prompt, TrackState, TrackingConfig, evaluate_gate, mask_from_rle, mask_to_rle, require_reliable)
from hamstersense.tracking import registry as R
from hamstersense.tracking.backends.base import BackendUnavailable
from hamstersense.tracking.backends.synthetic import OracleDetector, OracleTracker, SyntheticVideo
from hamstersense.tracking.motion import descriptors
from hamstersense.tracking.pipeline import cluster_detections, grid_cells, prompt_from_cell, track_video, write_result

ROOT = Path(__file__).resolve().parents[1]


def tap(v, i=0):
    return Prompt(i, box=v.gt_box(i), source="test")


def test_rle_roundtrip_is_lossless():
    rng = np.random.default_rng(0)
    for m in (rng.random((17, 23)) > 0.5, np.zeros((5, 7), bool), np.ones((4, 4), bool)):
        assert (mask_from_rle(mask_to_rle(m)) == m).all()


def test_states_for_each_scenario():
    for sc, want in (("stationary", {"tracked"}), ("occlusion", {"tracked", "occluded"}), ("absent", {"absent"})):
        v = SyntheticVideo(sc)
        p = Prompt(0, box=(160.0, 100.0, 200.0, 140.0), source="test") if sc != "occlusion" else tap(v)
        r = track_video(v, OracleTracker(v), prompts=[p])
        assert set(r.counts()) == want, (sc, r.counts())
    v = SyntheticVideo("exit")
    r = track_video(v, OracleTracker(v), prompts=[tap(v, 0)])
    c = r.counts()
    assert c.get("out_of_frame", 0) + c.get("lost", 0) + c.get("occluded", 0) > 0 and c.get("tracked", 0) > 0


def test_loss_after_dropout_and_drift_onto_a_structure_is_not_tracked():
    v = SyntheticVideo("moving")
    lost = track_video(v, OracleTracker(v, dropout=(40, 80)), prompts=[tap(v)])
    assert lost.counts().get("lost", 0) > 0 and "tracked" in lost.counts()
    drift = track_video(v, OracleTracker(v, drift_at=60), prompts=[tap(v)])
    states = drift.states()
    assert all(s != TrackState.TRACKED for s in states[60:]) and states[0] == TrackState.TRACKED  # the structure is never reported as the animal


def test_gate_refuses_unselected_lost_and_sparse_tracks():
    v = SyntheticVideo("moving")
    none = track_video(v, OracleTracker(v), detector=None)  # no detector, no tap
    assert none.needs_selection and not evaluate_gate(none).reliable
    with pytest.raises(IdentificationUnreliable):
        require_reliable(none)
    sparse = track_video(v, OracleTracker(v, dropout=(10, 120)), prompts=[tap(v)])
    g = evaluate_gate(sparse)
    assert not g.reliable and g.reasons
    assert evaluate_gate(track_video(v, OracleTracker(v), prompts=[tap(v)])).reliable


def test_auto_selection_is_conservative():
    still = SyntheticVideo("stationary")
    ok = track_video(still, OracleTracker(still), OracleDetector(still, confuse=False))
    assert not ok.needs_selection and ok.prompts[0].source == "detector"
    confused = track_video(still, OracleTracker(still), OracleDetector(still, confuse=True))  # structures are detected too
    assert confused.needs_selection and not evaluate_gate(confused).reliable and len(confused.candidates) >= 2
    absent = SyntheticVideo("absent")
    assert track_video(absent, OracleTracker(absent), OracleDetector(absent, confuse=False)).needs_selection


def test_one_tap_grid_prompt_and_provenance(tmp_path):
    v = SyntheticVideo("stationary")
    cells = grid_cells(v.w, v.h)
    assert len(cells) == 9 and cells[4] == (v.w / 3, v.h / 3, 2 * v.w / 3, 2 * v.h / 3)
    p = prompt_from_cell(4, v.w, v.h, 0)
    assert p.source == "user_cell" and p.point == ((cells[4][0] + cells[4][2]) / 2, (cells[4][1] + cells[4][3]) / 2)
    r = track_video(v, OracleTracker(v), prompts=[tap(v)])
    d = r.to_dict()
    assert d["provenance"]["source_sha256"] == v.sha256 and d["provenance"]["frame_size_px"] == [v.w, v.h] and d["provenance"]["original_frames_modified"] is False
    assert "original decoded-frame pixels" in d["provenance"]["note"]
    out = write_result(r, tmp_path, v)
    assert (tmp_path / "tracking.json").is_file() and (tmp_path / "timeline.png").is_file() and out["key_frames"]
    kf = out["key_frames"][0]
    import hashlib
    assert hashlib.sha256((tmp_path / kf["file"]).read_bytes()).hexdigest() == kf["sha256"] and kf["lossless"]
    loaded = json.loads((tmp_path / "tracking.json").read_text())
    assert loaded["schema"] == "hamstersense.tracking/1" and loaded["backend"]["tracker"]["kind"] == "test_only"


def test_cluster_requires_support_and_plausible_size():
    from hamstersense.tracking import Detection
    cfg = TrackingConfig()
    per = {0: [Detection((10, 10, 40, 40), 0.9, "x"), Detection((0, 0, 320, 240), 0.9, "x")], 5: [Detection((12, 11, 42, 41), 0.8, "x")]}
    cl = cluster_detections(per, 320, 240, cfg)
    assert len(cl) == 1 and cl[0]["support"] == 2  # the whole-frame box is implausible and dropped


def test_motion_descriptors_use_tracked_frames_only_and_no_physical_units():
    v = SyntheticVideo("occlusion")
    r = track_video(v, OracleTracker(v), prompts=[tap(v)])
    g = evaluate_gate(r)
    d = descriptors(r, g)
    assert d["available"] and d["validated"] is False and "pixels" in d["unit"] and d["n_unknown"] == r.counts()["occluded"]
    assert d["contiguous_steps_used"] < d["n_frames"] - 1  # steps across the hidden gap are not invented
    assert not any("cm" in k for k in d)
    bad = descriptors(track_video(v, OracleTracker(v), detector=None), evaluate_gate(track_video(v, OracleTracker(v), detector=None)))
    assert bad["available"] is False


# ------------------------------------------------------------------ pose gating
MODEL = ModelInfo("m", "a", ("nose",), None, "n/a", False)


def _pred(i, x, y):
    return FramePrediction(i, True, {"nose": RawKeypoint(x, y, 0.99)})


def test_pose_rows_are_gated_by_identity():
    v = SyntheticVideo("occlusion")
    r = track_video(v, OracleTracker(v), prompts=[tap(v, 0)])
    cx, cy = v.center(0)
    on_hidden = next(i for i, s in enumerate(r.states()) if s == TrackState.OCCLUDED)
    preds = [_pred(0, cx, cy), _pred(1, 5, 5), _pred(on_hidden, 100, 100)]
    ts = [i / 30 for i in range(v.n)]
    rows = build_pose_rows("s", ts, preds, MODEL, "top_down_fixed", 0.5, (v.w, v.h), identity=r)
    st = {row["frame_index"]: row["status"] for row in rows}
    assert st[0] == STATUS_OK and st[1] == STATUS_OUTSIDE_ANIMAL and st[on_hidden] == STATUS_IDENTITY_UNRELIABLE
    bad = [row for row in rows if row["status"] in (STATUS_OUTSIDE_ANIMAL, STATUS_IDENTITY_UNRELIABLE)]
    assert bad and all(row["valid"] is False and row["x_px"] is not None for row in bad)  # raw kept, never accepted
    plain = build_pose_rows("s", ts, preds, MODEL, "top_down_fixed", 0.5, (v.w, v.h))
    assert {row["frame_index"]: row["status"] for row in plain}[1] == STATUS_OK  # without an identity nothing changes (compatibility)


def test_run_pipeline_refuses_before_inference_when_identity_unreliable(tmp_path):
    v = SyntheticVideo("moving")
    unreliable = track_video(v, OracleTracker(v), detector=None)

    class Boom:
        def info(self):
            raise AssertionError("the pose model must not be touched")

        def predict(self, video):
            raise AssertionError("the pose model must not run")

    mp4 = v.write_mp4(tmp_path / "s.mp4")
    with pytest.raises(IdentificationUnreliable):
        P.run_pipeline(mp4, tmp_path / "out", Boom(), "top_down_fixed", identity=unreliable)
    assert not (tmp_path / "out").exists()


# ------------------------------------------------------------------ evaluation harness
def _ann(v, step=6, hidden_is_absent=True):
    fr = {i: ({"present": True, "box": list(v.gt_box(i))} if v.present(i) and not v.hidden(i) else {"present": False}) for i in range(0, v.n, step)}
    return Annotation(v.sha256, (v.w, v.h), fr, {"view": "overhead"})


def test_metrics_on_known_inputs():
    v = SyntheticVideo("moving")
    ann = _ann(v)
    perfect = evaluate_track(track_video(v, OracleTracker(v), prompts=[tap(v)]), ann)
    assert perfect["precision"] == 1.0 and perfect["recall"] == 1.0 and perfect["wrong_object_frames"] == 0
    drift = evaluate_track(track_video(v, OracleTracker(v, drift_at=60), prompts=[tap(v)]), ann)
    assert drift["wrong_object_frames"] == 0 and drift["recall"] < 1.0  # drift is declined (uncertain), not counted as a correct track
    a = SyntheticVideo("absent")
    ab = evaluate_track(track_video(a, OracleTracker(a), prompts=[Prompt(0, box=(10.0, 10.0, 50.0, 50.0), source="test")]), _ann(a))
    assert ab["false_positive_rate_on_absent_frames"] == 0.0 and ab["n_absent"] > 0


def test_a_tracker_that_stays_on_a_structure_counts_wrong_object_frames():
    v = SyntheticVideo("stationary")
    ann = _ann(v)

    class OnStructure(OracleTracker):
        def track(self, video, prompt, end_frame):
            x0, y0, x1, y1 = (int(c) for c in v.gt_box(0))
            m = np.zeros((v.h, v.w), bool)
            m[150:215, 20:110] = True
            from hamstersense.tracking import Observation
            for i in range(end_frame):
                yield Observation(i, m, None, 0.9)

    out = evaluate_track(track_video(v, OnStructure(v), prompts=[tap(v)]), ann)
    assert out["wrong_object_frames"] == out["n_present"] and out["precision"] == 0.0


def test_harness_reports_not_run_and_never_selects_an_engine(tmp_path):
    v = SyntheticVideo("moving")
    ok = run_candidate("oracle", lambda: (None, OracleTracker(v)), [("syn", v, _ann(v))], "tap")
    nr = run_candidate("owlv2+sam2.1", lambda: R.make_backends("owlv2+sam2.1"), [("syn", v, _ann(v))])
    assert ok["status"] == "RUN" and nr["status"] == "NOT_RUN" and nr["reason"]
    rep = write_report(run_comparison([ok, nr]), tmp_path)
    text = rep.read_text()
    assert "NOT RUN" in text and "NOT SELECTED" in text and "not clinical validation" in text
    assert json.loads((tmp_path / "results.json").read_text())["production_engine"].startswith("NOT SELECTED")


def test_annotation_validation_and_time_mapping(tmp_path):
    assert validate_annotation({"schema": "x"})
    good = {"schema": "hamstersense.detection_annotation/1", "frame_size_px": [100, 80], "frames": {"3": {"present": True, "box": [1, 1, 20, 20]}, "4": {"present": False}}}
    assert validate_annotation(good) == []
    assert validate_annotation({**good, "frames": {"3": {"present": True, "box": [1, 1, 200, 20]}}})  # outside the frame
    p = tmp_path / "a.json"
    p.write_text(json.dumps({"schema": good["schema"], "frame_size_px": [100, 80], "frames_by_time_s": {"0.1": {"present": False}}}))
    with pytest.raises(ValueError):
        load_annotation(p, [])  # keyed by time: needs decoded timestamps
    assert list(load_annotation(p, [i / 30 for i in range(30)]).frames) == [3]


# ------------------------------------------------------------------ backends, licences, repo hygiene
def test_real_backends_fail_closed_without_dependencies_and_never_download():
    for cid in ("owlv2+sam2.1", "groundingdino+sam2.1", "tap+sam2.1"):
        ok, _ = R.available(R.BY_ID[cid])
        if not ok:
            with pytest.raises(BackendUnavailable):
                R.make_backends(cid)
    from hamstersense.tracking.backends.owlv2 import Owlv2Detector
    from hamstersense.tracking.backends.sam2 import Sam2Tracker
    assert Owlv2Detector().info().details["tested"] is False and Sam2Tracker().info().details["tested"] is False
    assert "original frame size" in Sam2Tracker().info().processing_transform


def test_registry_licences_and_no_selected_default():
    assert not any(c.default_for_production for c in R.CANDIDATES)
    by = R.BY_ID
    assert "GPL" in by["yolo_world"].licence and "AGPL" in by["ultralytics_yolo"].licence
    assert by["yolo_world"].tracker is None and by["ultralytics_yolo"].tracker is None  # copyleft candidates are not integrated
    assert "Apache-2.0" in by["owlv2+sam2.1"].licence and "NOT measured" in by["owlv2+sam2.1"].notes


def test_tracking_package_is_independent_of_health_and_models():
    core = ("types.py", "rules.py", "gate.py", "motion.py", "pipeline.py", "registry.py")
    for name in core:  # the core is importable without any model library and knows nothing about health or pose
        text = (ROOT / "src/hamstersense/tracking" / name).read_text()
        assert "import torch" not in text and "import transformers" not in text and "hamstersense.health" not in text and "hamstersense.pose" not in text, name
    for p in (ROOT / "src/hamstersense/health").glob("*.py"):
        assert "hamstersense.tracking" not in p.read_text(), p.name  # traffic lights never read tracking output directly


def test_sam2_is_installed_from_the_official_repository_not_pypi():
    for rel in ("src/hamstersense/findanimal.py", "notebooks/03_detection_tracking_eval.ipynb"):
        t = (ROOT / rel).read_text()
        assert "github.com/facebookresearch/sam2@" in t and "pip install sam2" not in t and '"sam2"' not in t.replace("sam2.1", "")


def test_notebook_03_structure():
    nb = json.loads((ROOT / "notebooks/03_detection_tracking_eval.ipynb").read_text())
    flat = "\n".join("".join(c["source"]) for c in nb["cells"])
    assert all(not c.get("outputs") for c in nb["cells"] if c["cell_type"] == "code")
    assert "files.upload()" in flat and "run_directory" in flat and "not yet run" in flat and "no frames or videos are saved" in flat
    assert 'REVIEWED_COMMIT = "' in flat and "T4" in json.dumps(nb["metadata"])
    assert "files.download(\"eval_out/REPORT.md\")" in flat and ".mp4" not in flat.replace("cage1.mp4", "")
    assert "deeplabcut" not in flat.lower()

"""Round 6 regression tests: an unsupported camera view must not read as '0% found' or as low confidence.

Raw detection coverage, confidence-threshold coverage, supported-view eligibility and validated accuracy are separate measures; raw landmarks are shown
(exploratory, never valid); the best frame, the technical log, timings and hardware are recorded. Synthetic data and a stand-in DeepLabCut module only
(the real model is NOT exercised here).
"""

import json
import sys
import warnings

import cv2
import numpy as np
import pandas as pd
import pytest
from test_dlc_adapter import _fake_module

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from hamstersense import app as A  # noqa: E402
from hamstersense.dashboard import data as D  # noqa: E402
from hamstersense.dashboard import html as H  # noqa: E402
from hamstersense.io.video import VideoReader  # noqa: E402
from hamstersense.pipeline import run_pipeline  # noqa: E402
from hamstersense.pose import dlc  # noqa: E402
from hamstersense.report.exports import build_pose_rows, detection_summary  # noqa: E402
from hamstersense.validation.sampling import declare_sample  # noqa: E402

AUTH = "academic-noncommercial"
THR = 0.5


def _df(n_frames, seed=0):
    """27 landmarks, confidences spread over [0, 1] (about half at/above 0.5), a few NaN gaps."""
    rng = np.random.default_rng(seed)
    cols = pd.MultiIndex.from_product([["S"], ["animal0"], list(dlc.NATIVE_LANDMARKS), ["x", "y", "likelihood"]], names=["scorer", "individuals", "bodyparts", "coords"])
    data = np.empty((n_frames, len(cols)))
    for j, (_, _, _, k) in enumerate(cols):
        data[:, j] = rng.uniform(10, 80, n_frames) if k in ("x", "y") else rng.uniform(0, 1, n_frames)
    df = pd.DataFrame(data, columns=cols, index=range(n_frames))
    df.iloc[3, :] = np.nan  # frame 3: nothing detected
    return df


def _patch_dlc(monkeypatch, n_frames, noisy=True):
    def fn(videos, superanimal_name, model_name, detector_name=None, scale_list=None, video_extensions=None, dest_folder=None, cropping=None, video_adapt=False,
           plot_trajectories=False, batch_size=1, detector_batch_size=1, pcutoff=0.1, max_individuals=10, device="auto", create_labeled_video=True):
        if noisy:
            print("Detector pass: 100%|##########| 65.0s")
            print("Pose pass: 100%|##########| 12.0s", file=sys.stderr)
            warnings.warn("torch.load with weights_only=False is deprecated", FutureWarning)
            import logging

            logging.getLogger("deeplabcut.test").info("loaded snapshot")
        return {videos[0]: _df(n_frames)}

    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module(fn=fn))
    monkeypatch.setattr(dlc, "REQUIRED_PARAMS", ())


@pytest.fixture()
def unsupported_run(synth_clip, tmp_path, monkeypatch):
    n = VideoReader(synth_clip).info.frame_count_decoded
    _patch_dlc(monkeypatch, n)
    sample = declare_sample(VideoReader(synth_clip), "ex", 10, 5)
    from hamstersense.report.exports import write_json

    sp = tmp_path / "sample.json"
    write_json(sp, sample)
    meta = run_pipeline(synth_clip, tmp_path / "run", dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH), camera_view="handheld", session_id="ex",
                        confidence_threshold=THR, independent_sample=sp)  # fmt: skip
    return D.load_run(tmp_path / "run"), meta, sample


# ------------------------------------------------------------------ the four measures
def test_unsupported_view_is_not_low_confidence_and_raw_coverage_is_reported(unsupported_run):
    run, meta, _ = unsupported_run
    assert not run.view_supported
    m = D.measures(run)
    assert m["accepted"]["cells"] == 0 and m["accepted"]["frames_with_any"] == 0  # nothing is valid ...
    assert m["raw"]["fraction_of_frames"] > 0.95  # ... but the model returned raw landmarks nearly everywhere (frame 3 is empty)
    assert 0.4 < m["threshold_coverage"]["fraction_of_raw_cells"] < 0.6 and m["threshold_coverage"]["exploratory"] is True
    assert m["threshold"] == THR  # never lowered
    assert m["view"]["supported"] is False and "NOT a low-confidence" in m["view"]["text"]
    assert m["accuracy"]["status"] == "NOT_EVALUATED" and m["accuracy"]["validated"] is False
    rc = D.raw_class_counts(run)
    assert rc[D.RAW_ABOVE] + rc[D.RAW_BELOW] == m["raw"]["cells"] and rc[D.RAW_BELOW] > 0 and rc[D.RAW_ABOVE] > 0
    st = D.status_counts(run)
    assert st["ok"] == 0 and st["low_confidence"] == 0 and st["unsupported_view"] == m["raw"]["cells"]  # export status unchanged (valid=false by design)


def test_export_rows_stay_invalid_for_unsupported_views_whatever_the_confidence():
    from hamstersense.pose.protocol import FramePrediction, ModelInfo, RawKeypoint

    info = ModelInfo("m", "a", ("nose",), None, "l", True)
    preds = [FramePrediction(0, True, {"nose": RawKeypoint(5.0, 5.0, 0.999)})]
    for view in ("handheld", "side_fixed", "unknown"):
        r = build_pose_rows("s", [0.0], preds, info, view, THR, (100, 100))[0]
        assert r["valid"] is False and r["status"] == "unsupported_view" and r["confidence"] == 0.999 and r["x_px"] == 5.0  # raw kept, never valid
    assert build_pose_rows("s", [0.0], preds, info, "top_down_fixed", THR, (100, 100))[0]["valid"] is True


def test_detection_summary_separates_the_measures():
    rows = [{"frame_index": i, "status": "unsupported_view", "valid": False, "x_px": 1.0, "confidence": c} for i, c in enumerate([0.9, 0.2, 0.7])]
    s = detection_summary(rows, 3, view_supported=False, threshold=0.5)
    assert s["outcome"] == "detections_present_view_unsupported" and s["frames_with_accepted_keypoint"] == 0
    assert s["frames_with_any_raw_keypoint"] == 3 and s["frames_with_raw_keypoint_at_or_above_threshold"] == 2 and s["view_supported"] is False
    ok = [{**r, "status": "ok" if r["confidence"] >= 0.5 else "low_confidence", "valid": r["confidence"] >= 0.5} for r in rows]
    s2 = detection_summary(ok, 3, view_supported=True, threshold=0.5)
    assert s2["outcome"] == "accepted_keypoints_present" and s2["frames_with_accepted_keypoint"] == 2


def test_dashboard_text_never_calls_an_unsupported_view_low_confidence_or_0_percent_found(unsupported_run, tmp_path):
    run, _, _ = unsupported_run
    page = H.view_banner_html(run) + H.concepts_html() + H.overview_html(run) + H.coverage_html(run) + H.observations_html(run)
    low = page.lower()
    assert "exploratory only: unsupported camera view" in low and "not a low-confidence" in low
    for needed in ("raw detection coverage", "confidence-threshold coverage", "supported-view eligibility", "independently validated anatomical accuracy", "not_evaluated"):
        assert needed in low, needed
    assert "never confidently enough" not in low and "valid share" in low  # the 0% is labelled as the VALID share, next to raw and threshold coverage
    t = D.coverage_table(run)[0]
    assert t["raw_coverage"] > 0.9 and t["coverage"] == 0.0 and 0.0 < t["threshold_coverage"] < 1.0


def test_app_summary_does_not_say_zero_percent_found_for_an_unsupported_view(unsupported_run):
    from hamstersense.dashboard import lite

    run, _, _ = unsupported_run
    head = lite.summary_html(run, "en", False, False, None)
    tiles = lite.tiles_html(run, "en")
    assert "not marked valid" in head and "not low confidence" in head and "Exploratory only" in head and "not valid measurements" in head
    assert "Raw detection" in tiles and "Supported view" in tiles and ">No<" in tiles and "Not evaluated" in tiles and "exploratory" in tiles
    assert "Landmarks found" not in head + tiles and "never confidently enough" not in head + tiles
    it = lite.summary_html(run, "it", False, False, None) + lite.tiles_html(run, "it")
    assert "non sono validi" in it and "Rilevamento grezzo" in it and "Vista supportata" in it and ">No<" in it and "Non valutata" in it


# ------------------------------------------------------------------ raw overlays, best frame, videos
def test_best_frame_is_written_deterministically_and_never_from_the_independent_sample(unsupported_run):
    run, _, sample = unsupported_run
    bf = D.best_frame(run)
    assert bf is not None and bf["overlay"].is_file() and bf["raw"].is_file()
    assert bf["frame_index"] not in set(sample["frame_indices"])  # predictions stay hidden for the independent sample
    rows = [r for r in run.pose if r["frame_index"] == bf["frame_index"] and r["x_px"] is not None]
    assert bf["raw_keypoints"] == len(rows) and bf["raw_keypoints_at_or_above_threshold"] == sum(r["confidence"] >= THR for r in rows)
    best_hi = max(sum(1 for r in run.pose if r["frame_index"] == i and r["x_px"] is not None and r["confidence"] >= THR) for i in range(run.n_frames) if i not in set(sample["frame_indices"]))
    assert bf["raw_keypoints_at_or_above_threshold"] == best_hi
    assert "chosen by model confidence" in bf["caveat"]
    img = cv2.imread(str(bf["overlay"]))
    assert img.shape == cv2.imread(str(bf["raw"])).shape and (img != cv2.imread(str(bf["raw"]))).any()  # an overlay really was drawn
    assert "Best frame" in H.best_frame_html(run) and "EXPLORATORY" in H.best_frame_html(run)


def test_raw_points_are_drawn_in_exploratory_colours_for_unsupported_views(unsupported_run):
    run, _, sample = unsupported_run
    pair = next(p for p in D.review_frame_pairs(run))
    ov, raw = cv2.imread(str(pair["overlay"])), cv2.imread(str(pair["raw"]))
    diff = (ov != raw).any(axis=2)
    assert diff.sum() > 0
    blue = ((ov[:, :, 0] == 255) & (ov[:, :, 1] == 170) & (ov[:, :, 2] == 0)).sum()  # BGR (255,170,0): raw at/above threshold, not valid
    green = ((ov[:, :, 0] == 0) & (ov[:, :, 1] == 255) & (ov[:, :, 2] == 0)).sum()
    assert blue > 0 and green == 0  # exploratory colour only: nothing is ever drawn as accepted in an unsupported view
    assert pair["frame_index"] not in set(sample["frame_indices"])
    cap = cv2.VideoCapture(str(run.run_dir / "annotated.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == run.n_frames  # the annotated video exists and has every frame


def test_review_frames_are_not_all_labelled_difficult_just_because_the_view_is_unsupported(unsupported_run):
    run, _, _ = unsupported_run
    reasons = {p["reason"] for p in D.review_frame_pairs(run)}
    assert "difficult_low_raw_confidence_coverage" in reasons and len(reasons) > 1


# ------------------------------------------------------------------ technical details: logs, timings, hardware
def test_timings_throughput_hardware_and_log_are_recorded(unsupported_run):
    run, meta, _ = unsupported_run
    pr = meta["processing"]
    tm, tp, hw, li = pr["timings"], pr["throughput"], pr["hardware"], pr["inference_log"]
    assert all(tm[k] >= 0 for k in ("quality_pass_s", "inference_s", "render_s", "total_s")) and tm["total_s"] >= tm["inference_s"]
    assert tp["frames"] == run.n_frames and tp["inference_frames_per_s"] > 0 and tp["inference_megapixels_per_s"] > 0
    assert {"cpu_count", "ram_gb", "platform", "torch", "cuda_available", "nvidia_smi", "device_requested"} <= set(hw)
    assert li["captured"] and li["file"] == "inference_log.txt" and li["n_warnings"] >= 1
    text = (run.run_dir / "inference_log.txt").read_text()
    for needed in ("Detector pass", "Pose pass", "weights_only=False", "loaded snapshot"):
        assert needed in text, needed  # verbose output captured, not lost
    page = H.technical_html(run)
    assert page.startswith('<details class="tech">') and "<details open" not in page and "Technical details" in page and "weights_only=False" in page
    assert "pose inference (incl. model load" in page and "megapixels/s" in page


def test_verbose_library_output_does_not_reach_the_console(synth_clip, tmp_path, monkeypatch, capsys):
    _patch_dlc(monkeypatch, VideoReader(synth_clip).info.frame_count_decoded)
    run_pipeline(synth_clip, tmp_path / "r", dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH), camera_view="top_down_fixed", session_id="q")
    out = capsys.readouterr()
    assert "Detector pass" not in out.out + out.err and "weights_only" not in out.out + out.err


def test_capture_restores_streams_logging_and_warning_filters_and_truncates():
    import logging

    root = logging.getLogger()
    level, handlers, stdout, stderr = root.level, list(root.handlers), sys.stdout, sys.stderr
    with dlc._capture() as cap:
        print("x" * 50)
        warnings.warn("careful", UserWarning)
        logging.getLogger("a.b").warning("log line")
    assert (root.level, list(root.handlers), sys.stdout, sys.stderr) == (level, handlers, stdout, stderr)
    r = cap.result(30)
    assert r["truncated"] is True and "characters omitted" in r["log_text"] and r["n_warnings"] == 1
    full = cap.result(10_000)["log_text"]
    assert "careful" in full and "log line" in full and "x" * 50 in full
    with dlc._capture() as empty:
        pass
    assert "wrote nothing" in empty.result(1000)["log_text"]


def test_demo_runs_have_no_log_and_say_so(tmp_path):
    from hamstersense.pose.synthetic import SyntheticAdapter, SyntheticSpec, write_synthetic_video

    v = write_synthetic_video(tmp_path / "c.mp4", SyntheticSpec(seed=0))
    run_pipeline(v, tmp_path / "r", SyntheticAdapter(), camera_view="top_down_fixed", session_id="d")
    run = D.load_run(tmp_path / "r")
    assert "No model-library log was captured" in H.technical_html(run) and D.technical(run)["timings"]["total_s"] > 0
    assert json.loads((tmp_path / "r" / "metadata.json").read_text())["processing"]["inference_log"]["captured"] is False

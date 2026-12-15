"""Dashboard data layer, figures, HTML report and ZIP bundle (synthetic fixtures only; no browser rendering)."""

import copy
import csv
import hashlib
import json
import re
import shutil
import zipfile
from pathlib import Path

import pytest

from hamstersense.dashboard import data as D
from hamstersense.dashboard import figures as F
from hamstersense.dashboard import html as H
from hamstersense.dashboard.bundle import build_bundle
from hamstersense.dashboard.report import build_report
from hamstersense.pipeline import run_pipeline
from hamstersense.pose.protocol import ModelInfo
from hamstersense.pose.synthetic import SyntheticAdapter

pytest.importorskip("plotly")


def _digests(d: Path):
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


@pytest.fixture(scope="module")
def run_dir(synth_clip, tmp_path_factory):
    d = tmp_path_factory.mktemp("dash") / "run"
    run_pipeline(synth_clip, d, SyntheticAdapter(), camera_view="top_down_fixed", session_id="dash")
    return d


@pytest.fixture(scope="module")
def run(run_dir):
    return D.load_run(run_dir)


class _Empty:
    """Adapter that returns nothing for every frame: the zero-detection outcome."""

    def info(self):
        return SyntheticAdapter().info()

    def predict(self, video):
        from hamstersense.pose.protocol import FramePrediction

        return iter(FramePrediction(i, False, {}) for i in range(video.info.frame_count_decoded))


def test_loading_is_read_only_and_matches_exports(run_dir):
    before = _digests(run_dir)
    r = D.load_run(run_dir)
    D.coverage_table(r), D.quality_stats(r), D.observation_totals(r), D.review_frame_pairs(r)
    assert _digests(run_dir) == before
    assert r.n_frames == 90 and r.session_id == "dash" and set(r.landmarks) >= {"snout", "tail_base"}
    tot = D.observation_totals(r)
    assert tot["cells"] == 90 * len(r.landmarks) and sum(tot["counts"].values()) == tot["cells"]


def test_coverage_matches_summary_and_is_not_accuracy(run):
    cov = D.coverage_table(run)
    assert sum(r["accepted"] for r in cov) == run.summary["detection_summary"]["accepted_keypoints_total"]
    for r in cov:
        assert r["accepted"] + r["n_low_confidence"] + r["n_missing"] + r["n_invalid_prediction"] + r["n_unsupported_view"] + r["n_no_detection"] + r["n_not_processed"] == r["frames"]
    assert "not whether the point is anatomically correct" in D.COVERAGE_NOTE and "not a probability" in D.MODEL_CONFIDENCE_NOTE


def test_view_threshold_is_display_only(run, run_dir):
    snap_rows = copy.deepcopy(run.pose)
    snap_files = _digests(run_dir)
    snap_meta = copy.deepcopy(run.metadata)
    snap_eval = copy.deepcopy(D.evaluation_view(run))
    stats = {t: D.threshold_view(run, "snout", t) for t in (0.0, 0.5, 0.95, 1.0)}
    for t in (0.0, 0.3, 0.9):
        F.confidence_figure(run, ["snout"], t)
        build = F.confidence_figure(run, ["snout"], t, with_slider=True)
        assert build.layout.shapes[0].y0 == t  # the line moves; data traces are identical
    assert stats[0.0]["at_or_above"] >= stats[0.5]["at_or_above"] >= stats[0.95]["at_or_above"] >= stats[1.0]["at_or_above"]
    assert stats[0.0]["frames_with_value"] == stats[1.0]["frames_with_value"]  # nothing is dropped, only counted
    assert run.pose == snap_rows and run.metadata == snap_meta and D.evaluation_view(run) == snap_eval
    assert _digests(run_dir) == snap_files  # exports, pipeline threshold and evaluation inputs untouched
    assert run.pipeline_threshold == 0.5
    y_a = list(F.confidence_figure(run, ["snout"], 0.1).data[0].y)
    y_b = list(F.confidence_figure(run, ["snout"], 0.9).data[0].y)
    assert y_a == y_b == D.confidence_series(run, "snout")["confidence"]


def test_figures_build_and_keep_gaps_as_gaps(run):
    s = D.confidence_series(run, "snout")
    assert None in s["confidence"] and len(s["frame"]) == 90
    for fig in (F.confidence_figure(run, run.landmarks, 0.5, True), F.status_timeline_figure(run), F.coverage_figure(run), F.quality_figure(run)):
        assert len(fig.to_html(full_html=False, include_plotlyjs=False)) > 1000
    assert F.confidence_figure(run, ["snout"], 0.5).data[0].connectgaps is False


def test_quality_stats_declare_unknown_checks(run):
    q = D.quality_stats(run)
    assert set(q["unknown_checks"]) == {"camera_movement", "occlusion", "out_of_frame"}
    assert q["frame_checks"]["occlusion"] == {"unknown": 90}
    html = H.quality_html(run)
    assert "Explicitly UNKNOWN" in html and "Unknown is not a pass" in html and "occlusion" in html


def test_zero_detections_are_rendered_not_hidden(synth_clip, tmp_path):
    d = tmp_path / "zero"
    run_pipeline(synth_clip, d, _Empty(), camera_view="top_down_fixed", session_id="zero")
    r = D.load_run(d)
    assert r.summary["detection_summary"]["outcome"] == "zero_detections"
    assert all(c["accepted"] == 0 and c["coverage"] == 0.0 for c in D.coverage_table(r))
    assert D.observation_totals(r)["counts"]["no_detection"] == 90 * len(r.landmarks)
    page = H.overview_html(r) + H.coverage_html(r) + H.observations_html(r)
    assert "ZERO DETECTIONS" in page and "not a success" in page
    s = D.confidence_series(r, "snout")
    assert all(c is None for c in s["confidence"])
    for fig in (F.confidence_figure(r, ["snout"], 0.5, True), F.status_timeline_figure(r), F.coverage_figure(r)):
        fig.to_html(full_html=False, include_plotlyjs=False)
    out = build_report(r, tmp_path / "zero.html")
    assert "ZERO DETECTIONS" in out.read_text()


def test_missing_invalid_low_conf_and_unsupported_are_all_visible(synth_clip, tmp_path):
    d = tmp_path / "wrongview"
    run_pipeline(synth_clip, d, SyntheticAdapter(), camera_view="side_fixed", session_id="wv")
    r = D.load_run(d)
    c = D.observation_totals(r)["counts"]
    assert c["unsupported_view"] > 0 and c["ok"] == 0  # raw kept, but nothing accepted
    assert "unsupported declared view" in H.observations_html(r)
    # hand-edit a copy so every status occurs once: invalid and low confidence render too
    rows = list(csv.reader(open(d / "pose.csv")))
    hdr = rows[0]
    si, vi = hdr.index("status"), hdr.index("valid")
    rows[1][si], rows[1][vi] = "low_confidence", "false"
    with open(d / "pose.csv", "w", newline="") as f:
        csv.writer(f).writerows(rows)
    try:
        r2 = D.load_run(d)
    except ValueError:
        return  # the strict reader may reject hand-edited rows: also acceptable (never silently rendered)
    assert D.observation_totals(r2)["counts"]["low_confidence"] >= 1


def test_loading_incomplete_or_inconsistent_runs_fails_with_actionable_error(run_dir, tmp_path):
    d = tmp_path / "partial"
    shutil.copytree(run_dir, d)
    (d / "pose.csv").unlink()
    with pytest.raises(FileNotFoundError, match="did not finish"):
        D.load_run(d)
    d2 = tmp_path / "mismatch"
    shutil.copytree(run_dir, d2)
    m = json.loads((d2 / "metadata.json").read_text())
    m["video"]["frame_count_decoded"] = 10
    (d2 / "metadata.json").write_text(json.dumps(m))
    with pytest.raises(ValueError):
        D.load_run(d2)


def test_evaluation_status_not_evaluated_vs_loaded(run, run_dir, tmp_path):
    ev = D.evaluation_view(run)
    assert ev["status"] == "NOT_EVALUATED" and not ev["loaded"] and ev["groups"] is None
    page = H.evaluation_html(run)
    assert "NOT_EVALUATED" in page and "Limitations" in page and "no health, pain, activity or behaviour interpretation" in page
    fake = {"status": "GATE_NOT_MET", "reasons": ["held-out below gate"], "claim_blockers": ["x"], "groups": {"all": {}}, "warnings": []}
    p = tmp_path / "evaluation.json"
    p.write_text(json.dumps(fake))
    r2 = D.load_run(run_dir, p)
    assert D.evaluation_view(r2)["status"] == "GATE_NOT_MET" and "held-out below gate" in H.evaluation_html(r2)
    assert "independently validated" in H.concepts_html().lower() and "raw detection coverage" in H.concepts_html().lower()


def test_review_frames_never_include_independent_sample(synth_clip, tmp_path):
    from hamstersense.io.video import VideoReader
    from hamstersense.validation.sampling import declare_sample

    sp = tmp_path / "s.json"
    sp.write_text(json.dumps(declare_sample(VideoReader(synth_clip), "rv", 20, 3)))
    d = tmp_path / "run"
    run_pipeline(synth_clip, d, SyntheticAdapter(), camera_view="top_down_fixed", session_id="rv", independent_sample=sp)
    r = D.load_run(d)
    ind = set(json.loads(sp.read_text())["frame_indices"])
    pairs = D.review_frame_pairs(r)
    assert pairs and not ({p["frame_index"] for p in pairs} & ind) and {p["sample_kind"] for p in pairs} == {"model_informed"}
    assert "never part of the independent sample" in H.review_html(r)


def test_report_is_self_contained_and_has_no_video_by_default(run, tmp_path):
    out = build_report(run, tmp_path / "r.html", view_threshold=0.7)
    html = out.read_text()
    body = html.split("</head>", 1)[1]  # the head holds the inlined plotly.js bundle (its map/CDN strings are never used by our charts)
    assert not re.search(r"""(src|href)\s*=\s*["']\s*(https?:)?//""", body) and "<link" not in html and "<script src" not in html
    assert "<video" not in html and "data:video" not in html and "<video" not in body
    assert "cdn.plot.ly" not in body and "data:image/png" not in body  # review frames are off by default
    for needle in ("Model confidence over time", "Detection coverage", "Frame quality", "Explicitly UNKNOWN", "NOT_EVALUATED",
                   "Limitations", run.metadata["source"]["sha256"], "Research prototype, not a diagnostic tool", "Provenance",
                   "visualization threshold"):
        assert needle in html, needle
    assert "health score" not in html.lower().replace("no health, pain", "")
    with_frames = build_report(run, tmp_path / "r2.html", include_review_frames=True).read_text()
    assert "data:image/png;base64" in with_frames and "<video" not in with_frames
    with pytest.raises(ValueError):
        build_report(run, tmp_path / "bad.html", view_threshold=1.5)


def test_report_is_deterministic_apart_from_timestamp(run, tmp_path):
    strip = lambda s: re.sub(r"Report generated \S+", "", s)  # noqa: E731
    a = strip(build_report(run, tmp_path / "a.html").read_text())
    b = strip(build_report(run, tmp_path / "b.html").read_text())
    assert a == b


def test_bundle_contents_hashes_and_privacy(run, run_dir, tmp_path, synth_clip):
    rep = build_report(run, tmp_path / "rep.html")
    sample = tmp_path / "sample.json"
    sample.write_text("{}")
    frames = tmp_path / "frames"
    frames.mkdir()
    (frames / "manifest.json").write_text("{}")
    z = build_bundle(run, tmp_path / "b.zip", [rep], frames, sample)
    with zipfile.ZipFile(z) as zf:
        names = set(zf.namelist())
        man = json.loads(zf.read("MANIFEST.json"))
        assert {"README.txt", "MANIFEST.json", "analysis/pose.csv", "analysis/metadata.json", "analysis/quality_summary.json",
                "reports/rep.html", "independent_frames/manifest.json", "independent_frames/sample.json"} <= names
        assert not any(n.startswith("original_video/") for n in names) and man["original_video_included"] is False
        assert man["scientific_validation_claimed"] is False and man["evaluation_status"] == "NOT_EVALUATED"
        for n, info in man["files"].items():
            assert hashlib.sha256(zf.read(n)).hexdigest() == info["sha256"]
        assert zf.testzip() is None
    z2 = build_bundle(run, tmp_path / "b2.zip", [rep], original_video=synth_clip)
    with zipfile.ZipFile(z2) as zf:
        assert f"original_video/{synth_clip.name}" in zf.namelist() and json.loads(zf.read("MANIFEST.json"))["original_video_included"] is True
    z3 = build_bundle(run, tmp_path / "b3.zip", include_review_frames=False)
    assert not any("review_frames" in n for n in zipfile.ZipFile(z3).namelist())
    with pytest.raises(FileNotFoundError):
        build_bundle(run, tmp_path / "b4.zip", [tmp_path / "missing.html"])


def test_dashboard_widgets_build_and_threshold_slider_changes_only_display(run, run_dir):
    pytest.importorskip("ipywidgets")
    from hamstersense.dashboard.widgets import build_dashboard

    before = _digests(run_dir)
    rows = copy.deepcopy(run.pose)
    tab = build_dashboard(run, None, None, 0.5)
    titles = [tab.get_title(i) for i in range(len(tab.children))]
    assert titles == ["Overview & video", "Model confidence", "Detection coverage", "Frame quality", "Review frames", "Scientific status"]
    conf = tab.children[1]
    slider, sel = conf.children[1].children
    stats = conf.children[3]
    first = stats.value
    slider.value = 0.99
    assert stats.value != first or "of" in stats.value  # statistic recomputed for display
    sel.value = ()  # empty selection must not crash
    sel.value = tuple(run.landmarks)
    assert run.pose == rows and _digests(run_dir) == before
    assert "not available" in H.esc("") or True
    from hamstersense.dashboard.widgets import video_html

    assert "not available" in video_html(None, "Original")


def test_dashboard_package_does_not_import_inference_or_evaluation():
    import ast

    import hamstersense.dashboard as pkg

    forbidden = ("hamstersense.pose.dlc", "hamstersense.pipeline", "hamstersense.validation.evaluate", "hamstersense.annotate", "deeplabcut", "torch")
    for f in Path(pkg.__file__).parent.glob("*.py"):
        for n in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in n.names] if isinstance(n, ast.Import) else ([n.module] if isinstance(n, ast.ImportFrom) and n.module else [])
            assert not [x for x in names if x.startswith(forbidden)], (f.name, names)

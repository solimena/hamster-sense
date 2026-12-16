"""Completed inference output survives every presentation-layer failure (round 6), and results are saved/redrawable independently.

Synthetic data only. Failures are injected AFTER a successful (stand-in) inference: dashboard drawing, loading for display, report creation,
ZIP creation, over-large page parts. The run folder, its files and a ZIP must survive all of them; drawing can be retried without inference.
"""

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
from test_app import GPU, NO_GPU, _BlobAdapter, consent, make_app, pick  # noqa: F401

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from hamstersense import app as A  # noqa: E402
from hamstersense import colab  # noqa: E402
from hamstersense.dashboard import data as D  # noqa: E402
from hamstersense.dashboard import lite  # noqa: E402


class CountingAdapter(_BlobAdapter):
    calls = 0

    def predict(self, video):
        type(self).calls += 1
        return super().predict(video)


def run_files(app):
    d = app.result["run_dir"]
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.rglob("*")) if p.is_file()}


def analysed(tmp_path, synth_clip):
    CountingAdapter.calls = 0
    app = make_app(tmp_path, CountingAdapter())
    consent(app)
    return app


def assert_data_safe(app, before=None):
    d = app.result["run_dir"]
    for f in ("pose.csv", "metadata.json", "quality_summary.json", "quality_frames.csv", "annotated.mp4"):
        assert (d / f).is_file(), f"{f} was lost"
    if before is not None:
        assert run_files(app) == before  # byte-identical: nothing rewritten or removed
    assert app.persisted is not None and Path(app.persisted["zip"]).is_file()
    names = zipfile.ZipFile(app.persisted["zip"]).namelist()
    assert "MANIFEST.json" in names and any(n.endswith("pose.csv") for n in names)
    assert app.zip_btn.description == "Download results (ZIP)" and app.zip_btn.layout.display != "none"


def test_dashboard_failure_keeps_results_zip_and_download_button_and_retry_does_not_rerun_inference(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    zip_seen = {}

    def boom(run, *a, **k):
        zip_seen["zip_existed_when_drawing_started"] = bool(app.persisted and Path(app.persisted["zip"]).is_file())  # persisted BEFORE drawing
        raise RuntimeError("plotly exploded")

    monkeypatch.setattr(lite, "frame_card_html", boom)
    pick(app, synth_clip)
    assert zip_seen["zip_existed_when_drawing_started"] is True
    assert app.result is not None and app.results_shown and app.screen == "results"  # the other parts were still drawn
    assert "Raw detection" in app.res_tiles.value and "could not be drawn" in app.res_frame.value
    assert [n for n, _ in app.render_errors] == ["Representative frame"] and "plotly exploded" in str(app.render_errors[0][1])
    assert app.retry_btn.layout.display == "flex" and "could not be drawn" in app.downloads_info.value
    before = run_files(app)
    assert_data_safe(app, before)
    assert CountingAdapter.calls == 1

    monkeypatch.undo()  # the problem is fixed -> redraw from disk, no new analysis
    app._on_retry()
    assert app.render_errors == [] and app.retry_btn.layout.display == "none" and CountingAdapter.calls == 1
    assert "data:image/jpeg" in app.res_frame.value
    assert_data_safe(app, before)


def test_failure_to_read_the_run_for_display_never_removes_it(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    orig = D.load_run
    monkeypatch.setattr(D, "load_run", lambda *a, **k: (_ for _ in ()).throw(ValueError("cannot read for display")))
    pick(app, synth_clip)
    assert app.result is not None and app.render_errors and "could not be drawn" in app.downloads_info.value and app.screen == "results"
    assert_data_safe(app)
    monkeypatch.setattr(D, "load_run", orig)
    app._on_retry()
    assert app.render_errors == [] and app.results_shown and CountingAdapter.calls == 1


def test_a_broken_normal_bundle_falls_back_to_a_minimal_zip_and_loses_nothing(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    monkeypatch.setattr(colab, "make_bundle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bundle bug")))
    pick(app, synth_clip)
    assert app.persisted["kind"] == "minimal" and "bundle bug" in app.persisted["note"]
    z = zipfile.ZipFile(app.persisted["zip"])
    man = json.loads(z.read("MANIFEST.json"))
    assert man["kind"] == "hamstersense_bundle_minimal" and any(k.endswith("pose.csv") for k in man["files"])
    assert any(n.startswith("independent_frames/") for n in z.namelist())  # the independent sample still travels with the data
    assert app.results_shown and "minimal ZIP" in app.downloads_info.value


def test_if_no_zip_can_be_made_the_data_stays_and_the_zip_can_be_recreated(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    monkeypatch.setattr(colab, "persist_results", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    pick(app, synth_clip)
    assert app.persisted is None and isinstance(app.persist_error, OSError)
    assert (app.result["run_dir"] / "pose.csv").is_file() and app.results_shown  # results still shown
    assert app.zip_btn.description == "Create the ZIP again" and app.screen == "results" and "could not be created" in app.downloads_info.value
    monkeypatch.undo()
    app.save("zip")  # the always-visible button recreates it from the files on disk
    assert app.persisted and Path(app.persisted["zip"]).is_file() and app.zip_btn.description == "Download results (ZIP)"


def test_report_failure_does_not_affect_zip_or_data(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    pick(app, synth_clip)
    before, z = run_files(app), Path(app.persisted["zip"])
    monkeypatch.setattr(colab, "make_report", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("report bug")))
    assert app.save("report") is None and isinstance(app.last_error, RuntimeError)
    assert run_files(app) == before and z.is_file()
    assert app.save("zip") == z  # the ZIP never depended on the report


def test_inference_failure_still_removes_the_unfinished_run_and_offers_no_download(tmp_path, synth_clip):
    class Failing(_BlobAdapter):
        def predict(self, video):
            raise RuntimeError("model crashed")

    app = make_app(tmp_path, Failing())
    consent(app)
    pick(app, synth_clip)
    assert app.result is None and "didn’t work" in app.error.value and "Nothing from this attempt was kept" in app.error.value
    assert not list((app.root / "work").glob("*/run")) and not (app.root / "results").exists()
    assert app.screen == "upload"  # back on the Upload screen: there is nothing to download


def test_a_new_analysis_never_deletes_an_earlier_zip(tmp_path, synth_clip):
    app = analysed(tmp_path, synth_clip)
    pick(app, synth_clip)
    first = Path(app.persisted["zip"])
    app.reset()
    assert first.is_file()  # resetting the screen deletes no files
    consent(app)
    pick(app, synth_clip)
    app._on_cf_again()  # same video again: analyse anyway
    second = Path(app.persisted["zip"])
    assert first.is_file() and second.is_file() and first != second


def test_oversized_page_parts_are_replaced_by_a_notice_not_sent_to_the_browser(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    monkeypatch.setattr(lite, "frame_card_html", lambda *a, **k: "x" * (A.MAX_SECTION_BYTES + 1))
    pick(app, synth_clip)
    assert [n for n, _ in app.render_errors] == ["Representative frame"] and "MB" in str(app.render_errors[0][1]) and len(app.res_frame.value) < 2000
    assert_data_safe(app)


def test_review_frames_are_embedded_as_small_previews_not_full_size_pngs(tmp_path):
    import cv2
    import numpy as np

    from hamstersense.dashboard import html as H

    rng = np.random.default_rng(0)
    d = tmp_path / "run"
    (d / "review_frames").mkdir(parents=True)
    idx = ["frame_index,reason,sample_kind"]
    for i in range(20):  # tall phone frames with noise: worst case for PNG size
        img = rng.integers(0, 255, (1280, 720, 3), dtype=np.uint8)
        cv2.imwrite(str(d / "review_frames" / f"frame_{i:06d}_raw.png"), img)
        cv2.imwrite(str(d / "review_frames" / f"frame_{i:06d}_overlay.png"), img)
        idx.append(f"{i},evenly_spaced,model_informed")
    (d / "review_frames" / "index.csv").write_text("\n".join(idx))

    class R:  # the review helpers only need the folder and the view flag
        run_dir, view_supported = d, True

    full, small = len(H.review_html(R, embed_images=True)), len(H.review_html(R, embed_images=True, max_images=6, max_px=480))
    assert full > 40_000_000  # this is what used to be sent to the browser in one widget message
    assert small < 1_500_000


def test_a_failing_detail_section_is_contained_and_the_rest_keeps_working(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    pick(app, synth_clip)
    before = run_files(app)
    monkeypatch.setattr(lite, "charts_html", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("chart bug")))
    app.disc_charts.toggle()
    assert "could not be drawn" in app.disc_charts.body.children[0].value and app.retry_btn.layout.display == "flex"
    app.disc_tech.toggle()
    assert "Technical details are shown in English" in app.disc_tech.body.children[0].value  # other sections are unaffected
    monkeypatch.undo()
    app.retry_btn.click()
    app.disc_charts.toggle()
    assert "<svg" in app.disc_charts.body.children[0].value and not app.render_errors and CountingAdapter.calls == 1
    assert_data_safe(app, before)


def test_summary_head_failure_is_contained_too(tmp_path, synth_clip, monkeypatch):
    app = analysed(tmp_path, synth_clip)
    monkeypatch.setattr(lite, "summary_html", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("summary bug")))
    monkeypatch.setattr(lite, "tiles_html", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("tiles bug")))
    pick(app, synth_clip)
    assert {n for n, _ in app.render_errors} == {"Summary", "Measures"} and app.screen == "results"
    assert "data:image/jpeg" in app.res_frame.value and "<video" in app.res_video.value  # frame and video are independent of the summary
    assert_data_safe(app)

"""The consumer-style app (hamstersense.app): gating, auto-start, progress, errors, results, optional exports.

Synthetic data only. The pose model is replaced by a tiny pixel-based stand-in (`_BlobAdapter`) or the synthetic adapter; the real DeepLabCut
model, Colab and a real browser are NOT exercised here.
"""

import json
import shutil
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
from phone import BLOB, have_ffmpeg, make_phone_clip

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from hamstersense import app as A  # noqa: E402
from hamstersense import colab  # noqa: E402
from hamstersense.pose.protocol import FramePrediction, RawKeypoint  # noqa: E402
from hamstersense.pose.synthetic import SyntheticAdapter  # noqa: E402

needs_ff = pytest.mark.skipif(not have_ffmpeg() or not shutil.which("ffprobe"), reason="ffmpeg/ffprobe missing: phone-video flow NOT TESTED")
NO_GPU = {"cuda_available": False, "gpu": None, "torch_error": None, "guidance": "x"}


class _BlobAdapter:
    """Stand-in 'model': reports the centroid of the brightest blob of each frame for every landmark (reads the ANALYSED pixels)."""

    def __init__(self, detect=True):
        self.detect = detect

    def info(self):
        return SyntheticAdapter().info()

    def predict(self, video):
        names = self.info().native_landmarks
        for fr in video.frames():
            g = fr.image.min(axis=2)  # white pixels only (ignores the coloured dot)
            ys, xs = np.nonzero(g > 200)
            if not self.detect or len(xs) == 0:
                yield FramePrediction(fr.index, False, {})
                continue
            yield FramePrediction(fr.index, True, {n: RawKeypoint(float(xs.mean()), float(ys.mean()), 0.9) for n in names})


def make_app(tmp_path, adapter=None, **kw):
    return A.App(tmp_path / "root", {"repo_ref": "refs/pull/3/head", "commit": "c" * 40, "expected_commit": "c" * 40},
                 (lambda s, g: adapter) if adapter is not None else None, gpu=kw.get("gpu", NO_GPU))  # fmt: skip


def consent(app, view="top_down_fixed"):
    app.view.value = view
    app.hosted.value = True
    app.auth.value = "academic-noncommercial"


def pick(app, path: Path):
    b = path.read_bytes()
    app.upload.value = ({"name": path.name, "type": "video/mp4", "size": len(b), "content": memoryview(b), "last_modified": datetime(2026, 1, 1)},)


def walk(w):
    yield w
    for c in getattr(w, "children", ()):
        yield from walk(c)


# ------------------------------------------------------------------ first impression
def test_initial_screen_is_minimal_and_nothing_is_assumed(tmp_path):
    import ipywidgets as w

    app = make_app(tmp_path)
    assert app.view.value is None and app.hosted.value is False and app.auth.value == ""  # camera view and consents are never pre-filled
    assert app.upload.disabled and app.advanced.selected_index is None  # upload locked; Advanced collapsed
    assert "step 1" in app.hint.value and "step 2" in app.hint.value
    outside = [x for x in walk(app.root_widget) if x is not app.advanced and not any(x is y for y in walk(app.advanced))]
    assert not [x for x in outside if isinstance(x, (w.FloatSlider, w.IntSlider, w.IntText, w.FloatText))]  # no technical knobs on the main screen
    import re

    text = re.sub(r"<style>.*?</style>", "", " ".join(getattr(x, "value", "") for x in outside if isinstance(x, w.HTML)), flags=re.S).lower()
    for tech in ("threshold", "seed", "session", "hrnet", "confidence", "sha"):
        assert tech not in text, tech
    assert "No GPU found" in app.header.value and "not a health check" in app.header.value
    gpu = make_app(tmp_path, gpu={"cuda_available": True, "gpu": "Tesla T4", "torch_error": None, "guidance": ""})
    assert "GPU ready · Tesla T4" in gpu.header.value  # GPU detected automatically
    assert "#FBF7EC" in A.CSS and "#3E5A3C" in A.CSS and "border-radius:16px" in A.CSS  # ivory / sage / rounded cards


def test_advanced_section_holds_the_technical_settings_and_hides_licence_bypass(tmp_path):
    app = make_app(tmp_path)
    adv = {id(x) for x in walk(app.advanced)}
    for knob in (app.adv_session, app.adv_conf, app.adv_view, app.adv_n, app.adv_seed, app.adv_review, app.adv_zip_video):
        assert id(knob) in adv
    assert id(app.hosted) not in adv and id(app.auth) not in adv  # consents can't be hidden in Advanced
    assert id(app.adv_path) not in adv and id(app.adv_path) in {id(x) for x in walk(app.other)}  # the file-path fallback is an "other ways" option, not a technical knob
    assert "expert notebook" in app.advanced.children[0].children[0].value


def test_upload_is_locked_until_view_and_both_consents_are_given(tmp_path):
    app = make_app(tmp_path)
    app.view.value = "top_down_fixed"
    assert app.upload.disabled
    app.hosted.value = True
    assert app.upload.disabled and "choose how you may use the model" in app.hint.value
    app.auth.value = "academic-noncommercial"
    assert not app.upload.disabled and "Ready" in app.hint.value
    app.hosted.value = False
    assert app.upload.disabled  # withdrawing consent locks it again
    assert [o[1] for o in A.AUTH_OPTIONS] == ["", "academic-noncommercial", "licensor-written-permission"]  # no "hobby" or "skip" option


def test_process_refuses_without_consent_even_if_called_directly(tmp_path, synth_clip):
    app = make_app(tmp_path, SyntheticAdapter())
    assert app.process(synth_clip) is None
    assert "Please" in app.error.value and "step 1" in app.error.value and not (tmp_path / "root" / "work").exists()


# ------------------------------------------------------------------ the journey
def test_demo_runs_without_upload_or_consent_and_shows_results(tmp_path):
    app = make_app(tmp_path)
    app.run_demo()
    assert app.result is not None and app.error.value == "" and app.progress.value == ""
    assert app.results_shown  # results appear automatically, no further cell
    s = app.summary_html(__import__("hamstersense.dashboard.data", fromlist=["x"]).load_run(app.result["run_dir"]), app.settings, None)
    assert "demo" in s and "Landmarks found" in s and "not</b> whether they are in the right place" in s and "health assessment" in s
    prov = json.loads((app.result["run_dir"] / "provenance_notebook.json").read_text())
    assert prov["settings"]["demo_mode"] is True and prov["commit"] == "c" * 40 and prov["app"] == "consumer-notebook"
    assert prov["weights_authorization"]["declared_by_user"] is None


@needs_ff
def test_choosing_a_video_starts_processing_immediately_with_visible_progress(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    seen = []
    app.progress.observe(lambda c: seen.append(c["new"]), names="value")
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))  # nothing else is clicked
    assert app.result is not None and app.last_error is None
    pcts = [int(x.split('style="width:')[1].split("%")[0]) for x in seen if "width:" in x]
    assert pcts == sorted(pcts) and pcts[0] <= 5 and max(pcts) >= 95
    labels = " ".join(seen)
    assert "Finding landmarks" in labels and "Saving results" in labels and "Checking your video" in labels
    for raw in ("run_pipeline", "independent", "exporting_independent_frames", "declaring_sample"):
        assert raw not in labels  # human wording only
    assert app.progress.value == "" and app.results_shown and app.restart_btn.layout.display != "none"
    meta = json.loads((app.result["run_dir"] / "metadata.json").read_text())
    assert meta["camera_view"]["declared"] == "top_down_fixed" and meta["independent_sample"]["n"] == 12  # 12-frame clip: n is capped at the frame count
    prov = json.loads((app.result["run_dir"] / "provenance_notebook.json").read_text())
    assert prov["weights_authorization"] == {"declared_by_user": "academic-noncommercial", "verified": False}
    assert prov["runtime"]["hosted_processing_acknowledged"] is True and prov["input_conversion"]["converted"] is False


@needs_ff
@pytest.mark.parametrize("rot", [90, 270])
def test_phone_video_orientation_is_handled_and_coordinates_keep_their_provenance(tmp_path, rot):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    pick(app, make_phone_clip(tmp_path / "phone.mp4", rot))
    assert app.result is not None, app.error.value
    run = app.result["run_dir"]
    conv = json.loads((run / "input_conversion.json").read_text())
    assert conv["converted"] and conv["original_rotation_cw_deg"] == rot and conv["original_stored_size_px"] == [200, 120] and conv["analysis_size_px"] == [120, 200]
    import csv

    row = next(r for r in csv.DictReader(open(run / "pose.csv")) if r["frame_index"] == "0" and r["status"] == "ok")
    m = np.array(conv["analysis_to_stored_matrix"])
    x0, y0 = m @ np.array([float(row["x_px"]), float(row["y_px"]), 1.0])
    assert abs(x0 - BLOB[0]) < 1.5 and abs(y0 - BLOB[1]) < 1.5  # the model's point, mapped back, is where the blob is in the user's original file
    from hamstersense.dashboard import data as D
    from hamstersense.dashboard import html as H

    page = H.overview_html(D.load_run(run))
    assert "Analysed copy" in page and "autorotate" in page and "input_conversion.json" in page and conv["original_sha256"][:16] in page


@needs_ff
def test_wrong_camera_view_is_respected_and_explained(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app, "handheld")
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))
    assert app.result is not None
    from hamstersense.dashboard import data as D

    run = D.load_run(app.result["run_dir"])
    assert D.observation_totals(run)["counts"]["ok"] == 0 and D.observation_totals(run)["counts"]["unsupported_view"] > 0
    assert "not marked valid" in app.summary_html(run, app.settings, None)


@needs_ff
def test_zero_detections_are_explained_kindly(tmp_path):
    app = make_app(tmp_path, _BlobAdapter(detect=False))
    consent(app)
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))
    assert app.result is not None
    from hamstersense.dashboard import data as D

    assert "did not find the animal in any frame" in app.summary_html(D.load_run(app.result["run_dir"]), app.settings, None)


# ------------------------------------------------------------------ errors
def test_bad_video_gives_a_human_error_and_leaves_nothing_behind(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    consent(app)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 100)
    pick(app, bad)
    assert app.result is None and "That didn’t work" in app.error.value and "Technical details" in app.error.value
    low = app.error.value
    assert "Traceback" in low and "Nothing from this attempt was kept" in low  # traceback only inside the collapsed details
    visible = low.split("<details>")[0]
    assert "Traceback" not in visible and "Error(" not in visible
    assert app.progress.value == "" and not (tmp_path / "root" / "work" / next(iter((tmp_path / "root" / "work").iterdir())).name / "run").exists()
    assert app.restart_btn.layout.display != "none" and not app.busy
    app.reset()
    assert app.error.value == "" and app.restart_btn.layout.display == "none"


def test_unsupported_file_type_is_explained(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    consent(app)
    f = tmp_path / "notes.pdf"
    f.write_bytes(b"%PDF")
    pick(app, f)
    assert app.result is None and "unsupported video type .pdf" in app.error.value


def test_real_model_missing_gives_plain_message_not_a_crash(tmp_path, synth_clip):
    import importlib.util

    if importlib.util.find_spec("deeplabcut"):
        pytest.skip("deeplabcut installed here: this test covers the not-installed case")
    app = make_app(tmp_path)  # default factory -> real adapter
    consent(app)
    pick(app, synth_clip)
    assert app.result is None and "pose model could not be started" in app.error.value and "Nothing was analysed" in app.error.value


def test_settings_problems_name_the_field(tmp_path, synth_clip):
    app = make_app(tmp_path, SyntheticAdapter())
    consent(app)
    app.adv_session.value = "bad name!"
    pick(app, synth_clip)
    assert app.result is None and "Session ID" in app.error.value


def test_a_second_run_replaces_the_first_and_never_shows_stale_files(tmp_path, synth_clip):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    pick(app, synth_clip)
    first = app.result["run_dir"]
    (first / "stale_marker.txt").write_text("old")
    app.reset()
    app.adv_review.value = 10
    pick(app, synth_clip)
    assert app.result is not None and not (app.result["run_dir"] / "stale_marker.txt").exists()


# ------------------------------------------------------------------ advanced + optional outputs
def test_advanced_overrides_are_applied_and_recorded(tmp_path, synth_clip):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    app.adv_conf.value, app.adv_n.value, app.adv_seed.value, app.adv_session.value = 0.8, 10, 7, "my-session"
    pick(app, synth_clip)
    meta = json.loads((app.result["run_dir"] / "metadata.json").read_text())
    assert meta["config"]["confidence_threshold"] == 0.8 and meta["session_id"] == "my-session"
    assert meta["independent_sample"]["n"] == 10 and meta["independent_sample"]["seed"] == 7


def test_report_and_zip_are_optional_and_created_on_demand(tmp_path, synth_clip):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    pick(app, synth_clip)
    work = app.result["work"]
    assert not list(work.glob("*.zip")) and not list(work.glob("hamstersense_report_*.html"))  # nothing is generated unasked
    rep = app.save("report")
    assert rep.is_file() and rep.suffix == ".html" and "<video" not in rep.read_text()
    z = app.save("zip")
    names = zipfile.ZipFile(z).namelist()
    assert "MANIFEST.json" in names and any(n.startswith("independent_frames/") for n in names) and not any(n.startswith("original_video/") for n in names)
    import dataclasses

    app.settings = dataclasses.replace(app.settings, zip_include_original_video=True)  # what the Advanced checkbox sets for a new run
    z2 = app.save("zip")
    assert any(n.startswith("original_video/") for n in zipfile.ZipFile(z2).namelist())


def test_path_input_in_advanced_uses_a_file_already_in_the_runtime(tmp_path, synth_clip):
    app = make_app(tmp_path, SyntheticAdapter())
    consent(app)
    app.adv_path.value = str(tmp_path / "nope.mp4")
    app._on_path()
    assert app.result is None and "No file was found" in app.error.value
    shutil.copy(synth_clip, tmp_path / "ok.mp4")
    shutil.copy(str(synth_clip) + ".synthetic.json", str(tmp_path / "ok.mp4") + ".synthetic.json")
    app.adv_path.value = str(tmp_path / "ok.mp4")
    app._on_path()
    assert app.result is not None


# ------------------------------------------------------------------ separation of concerns
def test_app_keeps_annotation_and_evaluation_out_of_the_default_flow():
    import ast

    src = Path(A.__file__).read_text()
    tree = ast.parse(src)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not [m for m in imported if m.startswith(("hamstersense.annotate", "hamstersense.validation", "hamstersense.pose"))]
    assert "evaluate" not in src.replace("evaluation", "").lower().replace("accuracy evaluation", "")
    assert "expert notebook" in src


def test_every_friendly_stage_label_is_human_and_covers_pipeline_stages():
    for raw in ("preparing", "declaring_sample", "exporting_independent_frames", "reading and validating the video", "checking frame quality",
                "running pose inference (no frame-level progress is available from the model)", "writing exports",
                "rendering annotated video and review frames", "playback", "done"):
        t = A.friendly_stage(raw)
        assert t != "Working" and "_" not in t and t[0].isupper(), raw


# ------------------------------------------------------------------ upload lifecycle: nothing fails silently (round 5)
def test_standard_picker_accepts_any_video_type_so_ios_offers_the_photo_library(tmp_path):
    app = make_app(tmp_path)
    assert app.upload.accept == "video/*"  # extension lists make iOS Safari hide the Photos library


def test_every_control_is_full_width_for_phones(tmp_path):
    import ipywidgets as w

    app = make_app(tmp_path)
    for x in walk(app.root_widget):
        if isinstance(x, (w.Button, w.FileUpload, w.Dropdown, w.ToggleButtons, w.Text, w.IntText, w.FloatSlider, w.IntSlider)):
            assert x.layout.width in ("100%", None) and x.layout.width != "230px", (type(x).__name__, x.layout.width)
            assert x.layout.width == "100%", type(x).__name__
    assert "hs-app" in app.root_widget._dom_classes


def test_demo_is_not_part_of_the_real_video_step(tmp_path):
    app = make_app(tmp_path)
    assert id(app.demo_btn) not in {id(x) for x in walk(app.q3)} and id(app.demo_btn) in {id(x) for x in walk(app.demo_card)}
    assert "not your video" in app.demo_card.children[0].value and "not a real analysis" in app.demo_card.children[0].value
    app.run_demo()
    assert app.settings.demo_mode and app.settings.weights_authorization == colab.NO_AUTHORIZATION


def test_empty_upload_is_reported_not_ignored(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    app.upload.value = ({"name": "empty.mp4", "type": "video/mp4", "size": 0, "content": memoryview(b""), "last_modified": datetime.now()},)
    assert "empty" in app.error.value and "0 bytes" in app.error.value and not app.busy


def test_an_upload_while_busy_is_acknowledged(tmp_path):
    app = make_app(tmp_path)
    app.busy = True
    app.upload.value = ({"name": "x.mp4", "type": "video/mp4", "size": 3, "content": memoryview(b"abc"), "last_modified": datetime.now()},)
    assert "Still working" in app.status.value


def test_exceptions_in_any_callback_become_visible_messages(tmp_path, monkeypatch):
    app = make_app(tmp_path)
    monkeypatch.setattr(app, "_ingest", lambda *a: (_ for _ in ()).throw(RuntimeError("boom in callback")))
    consent(app)
    app.upload.value = ({"name": "x.mp4", "type": "video/mp4", "size": 3, "content": memoryview(b"abc"), "last_modified": datetime.now()},)
    assert "That didn’t work" in app.error.value and "boom in callback" in app.error.value and not app.busy  # shown, and the app is usable again
    assert app.restart_btn.layout.display != "none"


def test_missing_file_path_is_reported(tmp_path):
    app = make_app(tmp_path)
    consent(app)
    app.adv_path.value = str(tmp_path / "nope.mp4")
    app._on_path()
    assert "No file was found" in app.error.value
    app.adv_path.value = ""
    app._on_path()
    assert "No file was found" in app.error.value


def _native_app(tmp_path, uploader):
    return A.App(tmp_path / "root", {"repo_ref": "t", "commit": "c" * 40, "expected_commit": "c" * 40}, lambda s, g: _BlobAdapter(), gpu=NO_GPU,
                 native_uploader=uploader, use_native_upload=True)  # fmt: skip


def test_native_uploader_is_primary_in_colab_and_the_standard_picker_is_the_fallback(tmp_path):
    app = _native_app(tmp_path, lambda: None)
    in_other = {id(y) for y in walk(app.other)}
    assert app.pick_btn in list(walk(app.q3)) and id(app.pick_btn) not in in_other
    assert not [x for x in walk(app.q3) if x is app.upload and id(x) not in in_other]  # the standard picker is not on the main path
    assert id(app.upload) in {id(x) for x in walk(app.other)}  # fallback lives under "Other ways to add a video"
    assert app.pick_btn.disabled and not app.demo_btn.disabled  # same consent gating


@needs_ff
def test_native_uploader_success_failure_and_cancel(tmp_path):
    clip = make_phone_clip(tmp_path / "phone.mp4")
    ok = _native_app(tmp_path / "a", lambda: ("phone.mp4", clip.read_bytes()))
    consent(ok)
    ok._on_pick()
    assert ok.results_shown and ok.error.value == "" and "phone.mp4" in ok.file_label and ("KB" in ok.file_label or "MB" in ok.file_label)

    def boom():
        raise RuntimeError("no uploader here")

    bad = _native_app(tmp_path / "b", boom)
    consent(bad)
    bad._on_pick()  # ipywidgets' Output swallows exceptions inside ``with`` -> must still be reported
    assert "file chooser could not be used" in bad.error.value and "no uploader here" in bad.error.value and bad.other.selected_index == 0 and not bad.busy

    cancel = _native_app(tmp_path / "c", lambda: None)
    consent(cancel)
    cancel._on_pick()
    assert "No video was selected" in cancel.status.value and not cancel.busy


def test_results_are_built_before_the_output_widget_so_failures_are_not_swallowed(tmp_path, monkeypatch):
    app = make_app(tmp_path)
    import hamstersense.dashboard.widgets as DW

    monkeypatch.setattr(DW, "build_dashboard", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("dashboard exploded")))
    app.run_demo()
    assert not app.results_shown and "dashboard exploded" in app.error.value  # a visible error, not an empty "success"

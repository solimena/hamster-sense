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
class FakeEngine:
    """Stands in for hamstersense.engine.Engine: records calls, never installs or imports anything."""

    def __init__(self, cuda=True, fail=None, log=None):
        self.cuda, self.fail, self.log = cuda, fail, log if log is not None else []

    def ensure(self):
        self.log.append("ensure")
        if self.fail:
            raise self.fail
        return {"installed_now": False, "version": "3.0.3"}

    def verify_gpu(self, gpu):
        self.log.append("verify")
        return {**gpu, "cuda_available": self.cuda, "gpu": "Test GPU" if self.cuda else None, "source": "torch"}


GPU = {"cuda_available": True, "gpu": "Test GPU", "torch_error": None, "guidance": ""}  # default for tests that analyse: no GPU would (rightly) ask for confirmation first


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
                 (lambda s, g: adapter) if adapter is not None else None, gpu=kw.get("gpu", GPU), engine=kw.get("engine"))  # fmt: skip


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
    import re

    import ipywidgets as w

    app = make_app(tmp_path, gpu=NO_GPU)
    assert app.screen == "upload" and app.root_widget.children[1] is app.screens["upload"]
    assert app.view.value == "" and app.hosted.value is False and app.auth.value == ""  # camera view and consents are never pre-filled
    assert app.upload.disabled and not app.advanced.opened  # upload locked; Advanced collapsed
    assert "how it was filmed" in app.hint.value and "licence" in app.hint.value and "upload confirmation" in app.hint.value
    outside = [x for x in walk(app.screens["upload"]) if not any(x is y for y in walk(app.advanced.box))]
    assert not [x for x in outside if isinstance(x, (w.FloatSlider, w.IntSlider, w.IntText, w.FloatText))]  # no technical knobs on the main screen
    text = re.sub(r"<style>.*?</style>", "", " ".join(getattr(x, "value", "") for x in outside if isinstance(x, w.HTML)), flags=re.S).lower()
    for tech in ("threshold", "seed", "session", "hrnet", "confidence", "sha"):
        assert tech not in text, tech
    assert "No GPU" in app.up_head.value and "not a health check" in app.up_head.value
    gpu = make_app(tmp_path, gpu={"cuda_available": True, "gpu": "Tesla T4", "torch_error": None, "guidance": ""})
    assert "GPU ready · Tesla T4" in gpu.up_head.value  # GPU detected automatically


def test_design_system_tokens_and_no_warm_backgrounds():
    from hamstersense import ui_theme as T

    for tok in ("#F7F8F5", "#FFFFFF", "#426B50", "#DFEAE0", "#25332B"):
        assert tok in T.CSS.upper().replace("#FFF;", "#FFFFFF;") or tok in T.CSS, tok
    assert T.TOKENS == {"bg": "#F7F8F5", "card": "#FFFFFF", "primary": "#426B50", "secondary": "#DFEAE0", "text": "#25332B"}
    for old in ("#FBF7EC", "#FFFDF7", "#F5E8C0", "#D9CFB3", "#EFE9D6", "#F1ECDC"):  # the previous ivory / beige / brown palette
        assert old not in T.CSS.upper() and old not in Path(A.__file__).read_text().upper(), old
    assert "<script" not in T.CSS and "@import" not in T.CSS and "http" not in T.CSS.replace("http://www.w3.org/2000/svg", "")  # no external resources


def test_advanced_section_holds_the_technical_settings_and_hides_licence_bypass(tmp_path):
    app = make_app(tmp_path)
    adv = {id(x) for x in walk(app.advanced.box)}
    for knob in (app.adv_session, app.adv_conf, app.adv_view, app.adv_n, app.adv_seed, app.adv_review, app.adv_zip_video):
        assert id(knob) in adv
    assert id(app.hosted) not in adv and id(app.auth) not in adv  # consents can't be hidden in Advanced
    assert id(app.adv_path) not in adv and id(app.adv_path) in {id(x) for x in walk(app.other.box)}
    assert "expert notebook" in app.adv_intro.value.lower() or "notebook per esperti" in app.adv_intro.value.lower()


def test_upload_is_locked_until_view_and_both_consents_are_given(tmp_path):
    app = make_app(tmp_path)
    app.view.value = "top_down_fixed"
    assert app.upload.disabled
    app.hosted.value = True
    assert app.upload.disabled and "licence" in app.hint.value
    app.auth.value = "academic-noncommercial"
    assert not app.upload.disabled and "Ready" in app.hint.value
    app.hosted.value = False
    assert app.upload.disabled  # withdrawing consent locks it again
    assert [o[1] for o in app.auth.options] == ["", "academic-noncommercial", "licensor-written-permission"]  # no "hobby" or "skip" option


def test_process_refuses_without_consent_even_if_called_directly(tmp_path, synth_clip):
    app = make_app(tmp_path, SyntheticAdapter())
    assert app.process(synth_clip) is None
    assert app.screen == "upload" and "how it was filmed" in app.error.value and not (tmp_path / "root" / "work").exists()


# ------------------------------------------------------------------ the three screens
def test_screens_replace_each_other_and_are_never_stacked(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    seen = []
    orig = app._go
    app._go = lambda s: (seen.append((s, [id(c) for c in app.root_widget.children])), orig(s))[1]
    app.run_demo()
    assert [s for s, _ in seen] == ["processing", "results"]
    for name in ("upload", "processing", "results"):
        app._go(name)
        kids = app.root_widget.children
        assert len(kids) == 2 and kids[0] is app.top and kids[1] is app.screens[name]  # the bar + exactly one screen
    assert len({id(app.screens[k]) for k in app.screens}) == 10  # upload, processing, results, confirm, history + home, animal, checkin, diary + find
    assert not set(map(id, walk(app.screens["upload"]))) & set(map(id, walk(app.screens["processing"])))
    assert id(app.progress) not in {id(x) for x in walk(app.screens["upload"])} | {id(x) for x in walk(app.screens["results"])}


def test_demo_runs_without_upload_or_consent_and_shows_results(tmp_path):
    app = make_app(tmp_path)
    app.run_demo()
    assert app.result is not None and app.error.value == "" and app.screen == "results" and app.results_shown
    head, tiles = app.res_head.value, app.res_tiles.value
    assert "DEMO" in head and "Raw detection" in tiles and "Validated accuracy" in tiles and "Not evaluated" in tiles and "health assessment" in tiles
    assert "hs-tiles" in tiles and tiles.count('<div class="hs-tile ') == 4  # the four measures are four separate tiles
    prov = json.loads((app.result["run_dir"] / "provenance_notebook.json").read_text())
    assert prov["settings"]["demo_mode"] is True and prov["commit"] == "c" * 40 and prov["app"] == "consumer-notebook"
    assert prov["weights_authorization"]["declared_by_user"] is None


def test_results_show_frame_first_then_measures_then_actions_and_video(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    order = [x for x in walk(app.results_main) if x in (app.res_head, app.res_frame, app.res_tiles, app.actions, app.res_video, app.disc_charts.box, app.disc_tech.box)]
    assert order == [app.res_head, app.res_frame, app.res_tiles, app.actions, app.res_video, app.disc_charts.box, app.disc_tech.box]
    assert "data:image/jpeg;base64" in app.res_frame.value and "<video" in app.res_video.value  # the annotated frame and the video are on the page, no click needed
    for btn, label in ((app.report_btn, "View report"), (app.zip_btn, "Download results (ZIP)"), (app.restart_btn, "New analysis")):
        assert btn.description == label and id(btn) in {id(x) for x in walk(app.actions_row)}
    for d in (app.disc_charts, app.disc_review, app.disc_tech, app.disc_science, app.disc_orig):  # heavy detail is closed and not even built yet
        assert not d.opened and not d.loaded and d.body.layout.display == "none"
    assert "stroke-dasharray" not in app.res_frame.value + app.res_tiles.value  # no chart is drawn until asked for
    assert not [p for p in str(app.res_head.value + app.downloads_info.value).split() if p.startswith("/")]  # no filesystem path as the primary interaction


def test_detail_sections_build_only_when_opened_and_stay_small(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    for d in (app.disc_charts, app.disc_review, app.disc_tech, app.disc_science, app.disc_orig):
        d.toggle()
        assert d.opened and d.loaded and d.body.layout.display == "flex"
    charts = app.disc_charts.body.children[0].value
    assert "<svg" in charts and "stroke-dasharray" in charts and "hs-bars" in charts and "Plotly" not in charts
    assert "Technical details are shown in English" in app.disc_tech.body.children[0].value
    assert "NOT EVALUATED" in app.disc_science.body.children[0].value
    assert not app.render_errors
    app.disc_charts.toggle()
    assert not app.disc_charts.opened and app.disc_charts.body.layout.display == "none"
    for wd in (app.res_head, app.res_frame, app.res_tiles, app.res_video):
        assert len(wd.value) < app_limit()


def app_limit():
    return A.MAX_SECTION_BYTES


@needs_ff
def test_processing_screen_shows_filename_real_stages_and_no_invented_numbers(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    shots = []
    app.progress.observe(lambda c: shots.append((app.screen, c["new"])), names="value")
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))  # nothing else is clicked
    assert app.result is not None and app.last_error is None and app.screen == "results"
    assert shots and all(s == "processing" for s, _ in shots)
    import re

    joined = " ".join(h for _, h in shots)
    assert "phone.mp4" in joined and "Analysing your video" in joined
    for stage in ("Preparing your video", "Checking every frame", "Finding landmarks", "Saving results and drawing the video", "Saving to your history"):
        assert stage in joined
    assert not re.search(r"\d+\s*%", re.sub(r"style=\"[^\"]*\"", "", joined))  # no percentage anywhere
    for fake in ("remaining", "ETA", "minutes left", "seconds left", "Traceback", "run_pipeline", "exporting_independent_frames", "declaring_sample", "inference_log"):
        assert fake not in joined
    steps = [int(m) for h in (x for _, x in shots) for m in re.findall(r"Step (\d) of 5", h)]
    assert steps == sorted(steps) and steps[0] == 1 and steps[-1] == 5  # real stage counter only, never goes back
    assert "no frame-level" not in joined and "does not report its own progress" in joined  # honest about why there is no time estimate
    meta = json.loads((app.result["run_dir"] / "metadata.json").read_text())
    assert meta["camera_view"]["declared"] == "top_down_fixed" and meta["independent_sample"]["n"] == 12  # 12-frame clip: n is capped at the frame count
    prov = json.loads((app.result["run_dir"] / "provenance_notebook.json").read_text())
    assert prov["weights_authorization"] == {"declared_by_user": "academic-noncommercial", "verified": False}
    assert prov["runtime"]["hosted_processing_acknowledged"] is True and prov["input_conversion"]["converted"] is False


def test_stage_mapping_covers_every_pipeline_stage_in_order():
    seq = ["preparing", "checking your video", "declaring_sample", "exporting_independent_frames", "reading and validating the video", "checking frame quality",
           "running pose inference (no frame-level progress is available from the model)", "writing exports", "rendering annotated video and review frames", "playback", "done"]
    idx = [A.stage_index(s) for s in seq]
    assert None not in idx and idx == sorted(idx) and set(idx) == {0, 1, 2, 3}
    assert A.stage_index("something new") is None  # unknown text keeps the current stage instead of guessing
    assert len(A.STAGES) == 5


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
    assert "turned upright" in app.res_head.value  # the app tells the person, in plain words


@needs_ff
def test_wrong_camera_view_is_respected_and_explained(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app, "handheld")
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))
    assert app.result is not None
    from hamstersense.dashboard import data as D

    run = D.load_run(app.result["run_dir"])
    assert D.observation_totals(run)["counts"]["ok"] == 0 and D.observation_totals(run)["counts"]["unsupported_view"] > 0
    assert "not marked valid" in app.res_head.value and "Exploratory only" in app.res_head.value
    assert "No" in app.res_tiles.value and "exploratory" in app.res_tiles.value  # supported view: No; threshold coverage flagged exploratory


@needs_ff
def test_zero_detections_are_explained_kindly(tmp_path):
    app = make_app(tmp_path, _BlobAdapter(detect=False))
    consent(app)
    pick(app, make_phone_clip(tmp_path / "phone.mp4", 0))
    assert app.result is not None
    assert "did not find the animal in any frame" in app.res_head.value
    assert "no landmark in any eligible frame" in app.res_frame.value


# ------------------------------------------------------------------ errors
def test_bad_video_gives_a_human_error_on_the_upload_screen_and_leaves_nothing_behind(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    consent(app)
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 100)
    pick(app, bad)
    assert app.result is None and app.screen == "upload" and "That didn’t work" in app.error.value and "Technical details" in app.error.value
    low = app.error.value
    assert "Traceback" in low and "Nothing from this attempt was kept" in low  # traceback only inside the collapsed details
    visible = low.split("<details")[0]
    assert "Traceback" not in visible and "Error(" not in visible
    assert not (tmp_path / "root" / "work" / next(iter((tmp_path / "root" / "work").iterdir())).name / "run").exists()
    assert not app.busy and app.view.value == "top_down_fixed"  # recovery: the answers are still there, choose another video
    app.reset()
    assert app.error.value == "" and app.view.value == ""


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
    app = make_app(tmp_path, engine=FakeEngine())  # default factory -> real adapter (the engine step is faked; the model library really is absent)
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
    consent(app)  # the new analysis starts from empty answers
    app.adv_review.value = 10
    pick(app, synth_clip)
    assert app.screen == "confirm"  # the same video again: the saved result is offered first
    app._on_cf_again()
    assert app.result is not None and not (app.result["run_dir"] / "stale_marker.txt").exists()


def test_new_analysis_returns_to_upload_and_forgets_the_camera_view_and_consents(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    z = Path(app.persisted["zip"])
    app.restart_btn.click()
    assert app.screen == "upload" and app.result is None and app.view.value == "" and app.hosted.value is False and app.auth.value == ""
    assert app.upload.disabled and z.is_file()  # the earlier ZIP is never deleted


# ------------------------------------------------------------------ advanced + optional outputs
def test_advanced_overrides_are_applied_and_recorded(tmp_path, synth_clip):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    app.adv_conf.value, app.adv_n.value, app.adv_seed.value, app.adv_session.value = 0.8, 10, 7, "my-session"
    pick(app, synth_clip)
    meta = json.loads((app.result["run_dir"] / "metadata.json").read_text())
    assert meta["config"]["confidence_threshold"] == 0.8 and meta["session_id"] == "my-session"
    assert meta["independent_sample"]["n"] == 10 and meta["independent_sample"]["seed"] == 7


def test_zip_is_saved_at_once_and_the_full_report_file_is_on_demand(tmp_path, synth_clip):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    pick(app, synth_clip)
    work = app.result["work"]
    assert not list(work.glob("hamstersense_report_*.html"))  # the full report file is only made on request ...
    assert app.persisted and Path(app.persisted["zip"]).is_file() and Path(app.persisted["zip"]).parent == app.root / "results"  # ... the ZIP is saved at once
    rep = app.save("report")
    assert rep.is_file() and rep.suffix == ".html" and "<video" not in rep.read_text()
    z = app.save("zip")
    names = zipfile.ZipFile(z).namelist()
    assert "MANIFEST.json" in names and any(n.startswith("independent_frames/") for n in names) and not any(n.startswith("original_video/") for n in names)
    app.reset()
    consent(app)
    app.adv_zip_video.value = True  # the Advanced checkbox applies to the next analysis, whose ZIP is written right after inference
    pick(app, synth_clip)
    app._on_cf_again()  # same video as before: analyse again anyway
    assert any(n.startswith("original_video/") for n in zipfile.ZipFile(app.persisted["zip"]).namelist())


def test_download_buttons_hand_the_right_files_to_the_downloader(tmp_path):
    got = []
    app = A.App(tmp_path / "root", {"repo_ref": "t", "commit": "c" * 40, "expected_commit": "c" * 40}, None, gpu=GPU, downloader=lambda p: got.append(Path(p)) or "colab")
    app.run_demo()
    app.zip_btn.click()
    app.ann_btn.click()
    app.orig_btn.click()
    app.report_file_btn.click()
    assert [p.suffix for p in got] == [".zip", ".mp4", ".mp4", ".html"] and all(p.is_file() for p in got)
    assert got[0] == Path(app.persisted["zip"]) and "Download started" in app.dl_msg.value
    app.downloader = lambda p: "none"
    app.zip_btn.click()
    assert "Direct download is only available inside Colab" in app.dl_msg.value
    app.downloader = lambda p: (_ for _ in ()).throw(OSError("disk full"))
    app.zip_btn.click()
    assert "disk full" in app.dl_msg.value or "Unexpected failure" in app.dl_msg.value
    assert app.screen == "results" and Path(app.persisted["zip"]).is_file()  # a failed download changes nothing else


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


# ------------------------------------------------------------------ the report is rendered inside the app
def test_view_report_renders_a_readable_report_in_the_app_and_back_returns(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    before = set(app.root.rglob("*"))
    app.report_btn.click()
    assert app.report_open and app.screens["results"].children == (app.report_main,) and app.screen == "results"
    r = app.report_view.value
    for must in ("Report", "The four measures, kept separate", "Raw detection", "Supported view", "Validated accuracy", "Not evaluated", "Limits", "NOT EVALUATED",
                 "not a health check", "<svg", "Unknown" if False else "no health", "SHA-256"):
        assert must.lower() in r.lower(), must
    assert "Plotly" not in r and "<script" not in r and "hs-scroll" not in r
    assert set(app.root.rglob("*")) == before  # viewing needs no file and no download
    assert app.zip_btn2.description == "Download results (ZIP)" and app.back_btn.description == "Back to results"
    app.back_btn.click()
    assert not app.report_open and app.screens["results"].children == (app.results_main,)


def test_report_failure_leaves_results_and_downloads_intact(tmp_path, monkeypatch):
    from hamstersense.dashboard import lite

    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    monkeypatch.setattr(lite, "report_html", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("simulated report failure")))
    app.report_btn.click()
    assert app.report_open and "could not be drawn" in app.report_view.value and app.render_errors
    assert Path(app.persisted["zip"]).is_file() and app.zip_btn2.layout.display != "none"
    monkeypatch.undo()
    app.back_btn.click()
    app.retry_btn.click()
    app.report_btn.click()
    assert "The four measures" in app.report_view.value and not app.render_errors


# ------------------------------------------------------------------ language
def test_language_is_detected_automatically_and_can_be_overridden(tmp_path):
    it = A.App(tmp_path / "a", None, None, gpu=GPU, language_detector=lambda: "it-IT")
    assert it.lang == "it" and it.lang_source == "detector" and "Analizza un video" in it.up_head.value
    en = A.App(tmp_path / "b", None, None, gpu=GPU, language_detector=lambda: "de-CH")
    assert en.lang == "en"  # anything that is not Italian falls back to English
    none = A.App(tmp_path / "c", None, None, gpu=GPU, language_detector=lambda: None)
    assert none.lang == "en" and none.lang_source == "default"

    def boom():
        raise RuntimeError("no browser")

    assert A.App(tmp_path / "d", None, None, gpu=GPU, language_detector=boom).lang == "en"  # a failing detector never breaks the app
    assert A.App(tmp_path / "e", None, None, gpu=GPU, language="it", language_detector=lambda: "en").lang == "it"  # explicit wins
    it.lang_en.click()  # manual override
    assert it.lang == "en" and "Analyse a video" in it.up_head.value and "hs-on" in it.lang_en._dom_classes and "hs-on" not in it.lang_it._dom_classes
    it.lang_it.click()
    assert it.lang == "it" and "hs-on" in it.lang_it._dom_classes


def test_switching_language_keeps_the_persons_answers_and_translates_every_screen(tmp_path):
    app = make_app(tmp_path, SyntheticAdapter(), )
    consent(app, "side_fixed")
    app.set_language("it")
    assert (app.view.value, app.auth.value, app.hosted.value) == ("side_fixed", "academic-noncommercial", True)  # values stay, labels change
    labels = [o[0] for o in app.view.options]
    assert "Fissa, di lato" in labels and "Scegli…" in labels and app.pick_btn.description == "Scegli un video"
    assert "Posso caricare questo video" in app.hosted.description and "Pronto" in app.hint.value
    app.run_demo()
    assert "Analisi completata" in app.res_head.value and "Rilevamento grezzo" in app.res_tiles.value and "Accuratezza validata" in app.res_tiles.value
    assert app.report_btn.description == "Vedi il report" and app.zip_btn.description == "Scarica i risultati (ZIP)" and app.restart_btn.description == "Nuova analisi"
    app.report_btn.click()
    assert "Le quattro misure" in app.report_view.value and "NON VALUTATA" in app.report_view.value
    app.set_language("en")
    assert "The four measures" in app.report_view.value and "Analysis finished" in app.res_head.value  # the open report and the results follow the language
    assert (app.result is not None) and Path(app.persisted["zip"]).is_file()  # switching language never touches the analysis


def test_every_interface_string_exists_in_both_languages_with_matching_placeholders():
    import re

    from hamstersense import i18n

    assert i18n.LANGS == ("en", "it")
    for k, (en, it) in i18n._S.items():
        assert en.strip() and it.strip(), k
        assert sorted(re.findall(r"\{(\w+)\}", en)) == sorted(re.findall(r"\{(\w+)\}", it)), k
    for forbidden in ("diagnos", "healthy", "normal range", "pain score", "health score"):
        assert not [k for k, (en, it) in i18n._S.items() if forbidden in en.lower() and "no " not in en.lower() and "not " not in en.lower()], forbidden
    assert i18n.normalize_lang("it_CH") == "it" and i18n.normalize_lang("IT") == "it" and i18n.normalize_lang("en-GB") == "en" and i18n.normalize_lang("") == "en"


def test_italian_errors_are_in_italian(tmp_path):
    app = A.App(tmp_path / "root", None, None, gpu=GPU, language="it", engine=FakeEngine())
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 100)
    consent(app)
    app.upload.value = ({"name": "bad.mp4", "type": "video/mp4", "size": 400, "content": memoryview(bad.read_bytes()), "last_modified": datetime.now()},)
    assert "Qualcosa non ha funzionato" in app.error.value and "Dettagli tecnici" in app.error.value and "Di questo tentativo non è stato conservato nulla" in app.error.value


# ------------------------------------------------------------------ separation of concerns
def test_app_keeps_annotation_and_evaluation_out_of_the_default_flow():
    import ast

    src = Path(A.__file__).read_text()
    tree = ast.parse(src)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not [m for m in imported if m.startswith(("hamstersense.annotate", "hamstersense.validation", "hamstersense.pose"))]
    assert "evaluate_uploaded" not in src and "hamstersense.validation" not in src  # evaluation code is never called from the simple app
    assert "adv_expert" in src and "EXPERT_NOTEBOOK" in src


def test_presentation_layer_adds_no_health_claims_and_no_new_metrics():
    from hamstersense import i18n

    text = " ".join(en + " " + it for en, it in i18n._S.values()).lower()
    for banned in ("healthy", "pain score", "health score", "diagnosis:", "sano", "punteggio di salute", "punteggio del dolore"):
        assert banned not in text, banned
    assert "no health, pain, activity or normality inference" in text


# ------------------------------------------------------------------ upload lifecycle: nothing fails silently
def test_standard_picker_accepts_any_video_type_so_ios_offers_the_photo_library(tmp_path):
    app = make_app(tmp_path)
    assert app.upload.accept == "video/*"  # extension lists make iOS Safari hide the Photos library


def test_every_control_is_full_width_for_phones_and_screens_are_marked(tmp_path):
    import ipywidgets as w

    app = make_app(tmp_path)
    for x in walk(app.root_widget):
        if isinstance(x, (w.FileUpload, w.Dropdown, w.Text, w.IntText, w.FloatSlider, w.IntSlider)):
            assert x.layout.width == "100%", type(x).__name__
    for x in walk(app.screens["upload"]):
        if isinstance(x, w.Button) and x not in (app.lang_en, app.lang_it):
            assert x.layout.width in ("100%", None), x.description
    assert "hs-app" in app.root_widget._dom_classes


def test_demo_is_not_part_of_the_real_video_step(tmp_path):
    app = make_app(tmp_path)
    assert id(app.demo_btn) not in {id(x) for x in walk(app.drop)} and id(app.demo_btn) in {id(x) for x in walk(app.demo_card)}
    assert "not your video" in app.demo_title.value and "not a real analysis" in app.demo_title.value
    app.run_demo()
    assert app.settings.demo_mode and app.settings.weights_authorization == colab.NO_AUTHORIZATION


def test_empty_upload_is_reported_not_ignored(tmp_path):
    app = make_app(tmp_path, _BlobAdapter())
    consent(app)
    app.upload.value = ({"name": "empty.mp4", "type": "video/mp4", "size": 0, "content": memoryview(b""), "last_modified": datetime.now()},)
    assert "empty" in app.error.value and "0 bytes" in app.error.value and not app.busy and app.screen == "upload"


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
    assert app.screen == "upload"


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
    return A.App(tmp_path / "root", {"repo_ref": "t", "commit": "c" * 40, "expected_commit": "c" * 40}, lambda s, g: _BlobAdapter(), gpu=GPU,
                 native_uploader=uploader, use_native_upload=True)  # fmt: skip


def test_native_uploader_is_primary_in_colab_and_the_standard_picker_is_the_fallback(tmp_path):
    app = _native_app(tmp_path, lambda: None)
    in_other = {id(y) for y in walk(app.other.box)}
    assert app.pick_btn in list(walk(app.drop)) and id(app.pick_btn) not in in_other
    assert not [x for x in walk(app.drop) if x is app.upload]  # the standard picker is not on the main path
    assert id(app.upload) in in_other  # fallback lives under "Other ways to add a video"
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
    assert "file chooser could not be used" in bad.error.value and "no uploader here" in bad.error.value and bad.other.opened and not bad.busy

    cancel = _native_app(tmp_path / "c", lambda: None)
    consent(cancel)
    cancel._on_pick()
    assert "No video was selected" in cancel.status.value and not cancel.busy

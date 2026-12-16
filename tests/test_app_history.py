"""Round 8: private history, reopening without inference, duplicate detection, Drive opt-in, device indicators, no silent CPU fallback.

Synthetic data only. The pose model is a pixel-based stand-in; Google Drive is a plain folder behind an injected mounter; Colab and the real model
are NOT exercised here (see docs/TESTING.md).
"""

import hashlib
import re
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest
from test_app import GPU, NO_GPU, _BlobAdapter, consent, pick

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from hamstersense import app as A  # noqa: E402
from hamstersense import colab  # noqa: E402
from hamstersense import history as H  # noqa: E402
from hamstersense.pose.synthetic import SyntheticAdapter  # noqa: E402

BUILD = {"repo_ref": "t", "commit": "c" * 40, "expected_commit": "c" * 40}


class Counting(_BlobAdapter):
    calls = 0

    def predict(self, video):
        type(self).calls += 1
        return super().predict(video)


class Scientific(Counting):
    """Counts as a real model for the device indicator (is_scientific_inference) while still being a pixel stand-in."""

    def __init__(self, device="cuda", model_id="stand-in-model"):
        super().__init__()
        self.device, self.model_id = device, model_id

    def info(self):
        return replace(SyntheticAdapter().info(), model_id=self.model_id, adapter="tests.Scientific", is_scientific_inference=True, details={"device": self.device})


class Probe:
    peak = 0

    def __init__(self, *a, **k):
        pass

    def start(self):
        pass

    def stop(self):
        return type(self).peak


class Boom:
    def __call__(self, *a, **k):
        raise AssertionError("inference must not run")


def drive_dir(tmp_path):
    d = tmp_path / "gdrive"
    (d / "MyDrive").mkdir(parents=True, exist_ok=True)
    return d


def build(tmp_path, name="rt", adapter=None, gpu=GPU, drive=None, mounter=None, **kw):
    root = tmp_path / name
    drive = drive or drive_dir(tmp_path)
    hist = H.History(root / "history", mounter or (lambda mp: None), drive_mount_point=str(drive))
    got = []
    app = A.App(root, BUILD, (lambda s, g: adapter) if adapter is not None else None, gpu=gpu, history=hist,
                downloader=lambda p: (got.append(Path(p)), "colab")[1], **kw)  # fmt: skip
    app.downloaded = got
    return app


def analyse(app, clip, view="top_down_fixed"):
    consent(app, view)
    pick(app, clip)


@pytest.fixture(autouse=True)
def _reset_counters():
    Counting.calls = 0
    Probe.peak = 0


# ------------------------------------------------------------------ saving
def test_a_finished_analysis_is_saved_to_the_history_before_it_is_drawn(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    order = []
    orig_render, orig_save = app._render_results, app.history.save
    app._render_results = lambda: (order.append("render"), orig_render())[1]
    app.history.save = lambda *a, **k: (order.append("history"), orig_save(*a, **k))[1]
    analyse(app, synth_clip)
    assert order[:2] == ["history", "render"]  # persisted first, drawn second
    (en,) = app.history.list_all()[0]
    assert en.sha == hashlib.sha256(synth_clip.read_bytes()).hexdigest() and en.data["video"]["name"] == synth_clip.name and en.store_kind == "local"
    assert app.history_saved["store"] == "local" and "until Colab disconnects" in app._history_banner()
    assert "original_video" not in " ".join(en.data["files"]) and en.data["original_video_stored"] is False


def test_the_start_screen_shows_the_latest_saved_analysis_immediately(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    assert "No saved analyses yet" in app.hist_head.value and app.hist_btns.layout.display == "none"
    analyse(app, synth_clip)
    app.reset()
    assert app.screen == "upload" and synth_clip.name in app.hist_head.value and app.hist_btns.layout.display == "flex"
    assert "(1)" in app.hist_all_btn.description and "Colab disconnects" in app.hist_head.value


# ------------------------------------------------------------------ reopening without inference
def test_reopening_a_saved_analysis_runs_no_inference_and_shows_the_same_results(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    first_head, first_frames = app.res_head.value, app.result["metadata"]["video"]["frame_count_decoded"]
    en = app.history.list_all()[0][0]
    calls = Counting.calls
    app.reset()
    app.adapter_factory = Boom()  # any attempt to build a model now fails the test
    app._on_open_latest()
    assert app.screen == "results" and app.opened_entry.id == en.id and Counting.calls == calls
    assert app.result["metadata"]["video"]["frame_count_decoded"] == first_frames and app.res_head.value == first_head
    assert "Nothing was analysed again" in app.downloads_info.value and "never stored" in app.downloads_info.value
    assert app.res_frame.value and app.res_tiles.value and app.res_video.value  # frame, the four measures and the video area are drawn
    assert not app._ann_path().is_file() and "not kept in a compact archive" in app.res_video.value  # compact: the video was never kept, and the page says so
    assert "Compact archive" in app.res_device.value and "Not available: your video" in app.res_device.value
    app._on_view_report()  # the in-app report works from the saved files
    assert app.report_open and "Report" in app.report_view.value
    app._on_back()
    app.disc_charts.toggle()
    assert app.disc_charts.loaded and not [x for x in app.render_errors]
    # the ZIP is built on demand from the saved files and never contains an original video
    z = app.save("zip")
    assert z.is_file() and "MANIFEST.json" in zipfile.ZipFile(z).namelist() and not any(n.startswith("original_video/") for n in zipfile.ZipFile(z).namelist())
    assert app.downloaded[-1] == z


def test_a_damaged_saved_analysis_is_reported_and_nothing_else_is_lost(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    en = app.history.list_all()[0][0]
    (en.path / "work" / "run" / "pose.csv.xz").write_bytes(b"x")
    app.reset()
    app._open_history()
    app.open_entry(en.id)
    assert app.screen == "history" and "could not be opened" in app.hs_msg.value and "damaged" in app.hs_msg.value
    assert app.result is None and not app.busy


# ------------------------------------------------------------------ duplicates
def test_the_same_video_with_the_same_setup_offers_the_saved_result_first(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    assert Counting.calls == 1
    app.reset()
    analyse(app, synth_clip)
    assert app.screen == "confirm" and Counting.calls == 1 and not app.busy
    assert "already analysed" in app.cf_html.value and "same video, model, settings and software" in app.cf_html.value
    assert app.cf_open.layout.display == "flex" and app.cf_again.layout.display == "flex" and app.cf_cpu.layout.display == "none"
    app._on_cf_open()
    assert app.screen == "results" and app.opened_entry is not None and Counting.calls == 1  # opened, not recomputed
    assert len(app.history.list_all()[0]) == 1


def test_analyse_again_anyway_adds_a_separate_entry_and_keeps_the_old_one(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    first = app.history.list_all()[0][0].id
    app.reset()
    analyse(app, synth_clip)
    app._on_cf_again()
    assert app.screen == "results" and Counting.calls == 2
    ids = [e.id for e in app.history.list_all()[0]]
    assert len(ids) == 2 and first in ids


@pytest.mark.parametrize("change,word", [("settings", "settings"), ("model", "model"), ("software", "software versions")])
def test_same_video_with_a_different_model_settings_or_software_is_told_apart(tmp_path, synth_clip, monkeypatch, change, word):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    consent(app)
    if change == "settings":
        app.adv_conf.value = 0.7
    elif change == "model":
        app.adapter_factory = lambda s, g: Scientific(model_id="another-model")
    else:
        real = colab.package_versions
        monkeypatch.setattr(colab, "package_versions", lambda: {**real(), "torch": "9.9.9"})
    pick(app, synth_clip)
    assert app.screen == "confirm" and "analysed before" in app.cf_html.value and f"different {word}" in app.cf_html.value
    assert "same video, model, settings and software" not in app.cf_html.value
    app._on_cf_open()  # the earlier result can still be opened
    assert app.opened_entry is not None


def test_a_different_video_is_never_confused_with_an_earlier_one(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    other = tmp_path / "other.mp4"
    shutil.copy(synth_clip, other)
    with open(other, "ab") as f:
        f.write(b"\0" * 7)  # different bytes -> different SHA-256 (the trailing bytes are ignored by the decoder)
    analyse(app, other)
    assert app.screen == "results" and Counting.calls == 2 and len(app.history.list_all()[0]) == 2


def test_demo_runs_are_not_treated_as_duplicates(tmp_path):
    app = build(tmp_path)
    app.run_demo()
    app.reset()
    app.run_demo()
    assert app.screen == "results" and len(app.history.list_all()[0]) == 2


# ------------------------------------------------------------------ device indicators and the CPU rule
def test_without_a_gpu_nothing_starts_until_slow_cpu_is_confirmed(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting(), gpu=NO_GPU)
    assert "No GPU" in app.up_head.value
    analyse(app, synth_clip)
    assert app.screen == "confirm" and app.pending["kind"] == "cpu" and Counting.calls == 0 and not (app.root / "work").exists()
    assert "No GPU: this will be slow" in app.cf_html.value and "many times longer" in app.cf_html.value and "no time estimate" in app.cf_html.value
    assert app.cf_cpu.layout.display == "flex" and app.cf_open.layout.display == "none"
    assert "erase" in app.cf_html.value  # not connected to Drive: the restart would lose the history, and the person is told
    app._on_cf_cancel()
    assert app.screen == "upload" and "Nothing was analysed" in app.status.value and Counting.calls == 0 and not app.result
    pick(app, synth_clip)
    assert app.screen == "confirm"
    app._on_cf_cpu()
    assert app.screen == "results" and Counting.calls == 1
    assert app.result["device"]["cpu_confirmed_by_user"] is False  # the stand-in is not a real model: nothing to confirm in the record


def test_the_real_model_path_refuses_to_run_on_a_cpu_without_confirmation(tmp_path, synth_clip):
    s = colab.Settings(camera_view="top_down_fixed", session_id="x", hosted_processing_ack=True, weights_authorization="academic-noncommercial")
    with pytest.raises(colab.CpuNotConfirmed, match="not confirmed"):
        colab._make_adapter(s, NO_GPU)
    prov = colab.collect_provenance(s, "r", "c" * 40, "", {"gpu": NO_GPU})
    w = tmp_path / "w"
    w.mkdir()
    with pytest.raises(colab.CpuNotConfirmed):
        colab.analyze(synth_clip, w, s, prov)  # no adapter given, no GPU, no confirmation -> refuses before any model is built
    assert not (w / "run").exists()


def test_the_inference_device_is_reported_from_what_happened_not_from_what_was_requested(tmp_path, synth_clip, monkeypatch):
    monkeypatch.setattr(colab, "DeviceProbe", Probe)
    # GPU requested and CUDA memory was used -> "ran on the GPU"
    Probe.peak = 3 * 10**8
    gpu_app = build(tmp_path, "gpu", adapter=Scientific("cuda"))
    analyse(gpu_app, synth_clip)
    assert "Inference ran on the GPU · Test GPU" in gpu_app.res_device.value and gpu_app.result["device"]["observed"] == "gpu"
    # GPU available and requested, but no CUDA memory was used -> NOT claimed as GPU
    Probe.peak = 0
    odd = build(tmp_path, "odd", adapter=Scientific("cuda"))
    analyse(odd, synth_clip)
    assert odd.result["device"]["observed"] == "unknown" and "not confirmed" in odd.res_device.value and "may have used the CPU" in odd.res_device.value
    # no GPU, the person confirmed CPU -> "ran on the CPU (you confirmed)", recorded as such
    cpu = build(tmp_path, "cpu", adapter=Scientific("cpu"), gpu=NO_GPU)
    analyse(cpu, synth_clip)
    cpu._on_cf_cpu()
    assert cpu.result["device"]["observed"] == "cpu" and cpu.result["device"]["cpu_confirmed_by_user"] is True and "CPU (you confirmed)" in cpu.res_device.value
    # the stored entry keeps the record, and the history row shows it
    row = cpu._entry_html(cpu.history.list_all()[0][0])
    assert "CPU" in row
    cpu.reset()
    cpu._on_open_latest()
    assert "CPU (you confirmed)" in cpu.res_device.value  # reopened from the saved record, not recomputed


def test_the_gpu_chip_on_the_start_screen_names_the_gpu(tmp_path):
    assert "GPU ready · Test GPU" in build(tmp_path).up_head.value
    assert "No GPU: CPU only, slow (asks first)" in build(tmp_path, "n", gpu=NO_GPU).up_head.value


# ------------------------------------------------------------------ Google Drive opt-in and recovery
def test_drive_is_opt_in_and_a_refusal_keeps_everything_working(tmp_path, synth_clip):
    seen = []

    def refuse(mp):
        seen.append(mp)
        raise RuntimeError("permission declined")

    app = build(tmp_path, adapter=Counting(), mounter=refuse)
    assert seen == [] and app.drive_btn.layout.display == "flex" and "Google will ask you to allow access" in app.drive_hint.value
    assert "never your video" in app.drive_hint.value and "technically see your Drive" in app.drive_hint.value  # the access is stated honestly
    app._on_drive()
    assert len(seen) == 1 and "could not be connected" in app.drive_msg.value and "permission declined" in app.drive_msg.value and app.history.drive is None
    analyse(app, synth_clip)
    assert app.history_saved["store"] == "local" and app.screen == "results"


def test_after_a_disconnection_the_results_come_back_from_drive_without_rerunning_inference(tmp_path, synth_clip):
    drive = drive_dir(tmp_path)
    first = build(tmp_path, "runtime1", adapter=Counting(), drive=drive)
    first._on_drive()
    assert first.history.drive is not None and "saved in your own Google Drive" in first.hist_head.value and first.drive_btn.layout.display == "none"
    analyse(first, synth_clip)
    assert first.history_saved["store"] == "drive" and "in Google Drive" in first._history_banner()
    frames = first.result["metadata"]["video"]["frame_count_decoded"]
    calls = Counting.calls
    # the Colab runtime is recycled: a new root, a new App; only Drive remains
    second = build(tmp_path, "runtime2", adapter=Boom(), drive=drive)
    assert "No saved analyses yet" in second.hist_head.value and "Colab disconnects" in second.hist_head.value
    second._on_drive()
    assert synth_clip.name in second.hist_head.value and second.hist_btns.layout.display == "flex"
    second._on_open_latest()
    assert second.screen == "results" and second.result["metadata"]["video"]["frame_count_decoded"] == frames and Counting.calls == calls
    # and the same video analysed again is recognised as already done (the duplicate check also reads Drive)
    second.reset()
    second.adapter_factory = lambda s, g: Counting()
    analyse(second, synth_clip)
    assert second.screen == "confirm" and "already analysed" in second.cf_html.value


def test_a_drive_write_failure_keeps_the_results_in_the_session_and_says_so(tmp_path, synth_clip, monkeypatch):
    app = build(tmp_path, adapter=Counting())
    app._on_drive()
    monkeypatch.setattr(app.history.drive, "add", lambda *a, **k: (_ for _ in ()).throw(OSError("Drive quota exceeded")))
    analyse(app, synth_clip)
    assert app.screen == "results" and app.history_saved["fell_back"] and "Drive quota exceeded" in app.downloads_info.value and "saved temporarily" in app.downloads_info.value.lower()
    assert app.persisted and Path(app.persisted["zip"]).is_file()  # the ZIP is unaffected


def test_connecting_drive_later_offers_to_copy_what_only_exists_in_the_session(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    assert app.copy_btn.layout.display == "none"
    app._on_drive()
    assert app.copy_btn.layout.display == "flex" and "Copy 1" in app.copy_btn.description
    app._on_copy()
    assert "Copied 1" in app.drive_msg.value and app.copy_btn.layout.display == "none" and app.history.local_only() == []


def test_a_finished_run_that_was_never_saved_is_recovered_when_the_app_starts_again(tmp_path, synth_clip, monkeypatch):
    app = build(tmp_path, adapter=Counting())
    monkeypatch.setattr(app.history, "save", lambda *a, **k: (_ for _ in ()).throw(H.HistoryError("simulated: the runtime died while saving")))
    analyse(app, synth_clip)
    assert app.history_error is not None and "Could not save to the history" in app.downloads_info.value and app.history.list_all()[0] == []
    # the kernel is restarted, the files in /content/work are still there
    again = build(tmp_path, adapter=Boom())
    (en,) = again.history.list_all()[0]
    assert en.data["recovered"] is True and again.recovered and "were found and added to your history" in again.hist_head.value.replace("(es)", "").replace("analysis ", "")
    again._on_open_latest()
    assert again.screen == "results" and again.result is not None
    # restarting once more does not import it twice
    third = build(tmp_path, adapter=Boom())
    assert len(third.history.list_all()[0]) == 1 and third.recovered == []


def test_opening_a_saved_analysis_does_not_create_a_second_copy_on_the_next_start(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    app._on_open_latest()  # restores into work/history-<id>
    again = build(tmp_path, adapter=Boom())
    assert len(again.history.list_all()[0]) == 1 and again.recovered == []


# ------------------------------------------------------------------ history screen: list, export, delete
def test_the_history_screen_lists_exports_and_deletes_one_analysis_at_a_time(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    app.adv_conf.value = 0.6
    analyse(app, synth_clip)
    app._on_cf_again()
    app.reset()
    app._open_history()
    ids = [e.id for e in app.history.list_all()[0]]
    assert app.screen == "history" and len(ids) == 2 and len(app.hs_list.children) == 2 and "(2)" in app.hs_head.value
    assert app.root_widget.children == (app.top, app.screens["history"])  # one screen at a time
    # export without opening: a ZIP of just that analysis, handed to the downloader, no inference
    app.adapter_factory = Boom()
    app.export_entry(ids[0])
    z = app.downloaded[-1]
    assert z.suffix == ".zip" and "MANIFEST.json" in zipfile.ZipFile(z).namelist() and "Download started" in app.hs_msg.value
    assert not list((app.root / "work").glob("export-*"))  # scratch copy removed
    # delete needs a second, explicit tap
    app._ask_delete(ids[0])
    assert app.confirm_delete == ids[0] and "permanently" in " ".join(getattr(c, "value", "") for row in app.hs_list.children for c in row.children)
    app._cancel_delete()
    assert len(app.history.list_all()[0]) == 2
    app._ask_delete(ids[0])
    app.delete_entry(ids[0])
    left = [e.id for e in app.history.list_all()[0]]
    assert left == [ids[1]] and not (tmp_path / "rt" / "history" / "entries" / ids[0]).exists() and "Deleted" in app.hs_msg.value
    assert (tmp_path / "rt" / "history" / "entries" / ids[1] / "entry.json").is_file()  # the other analysis is untouched
    assert len(app.hs_list.children) == 1


def test_deleting_from_drive_explains_the_drive_trash(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    app._on_drive()
    analyse(app, synth_clip)
    en = app.history.list_all()[0][0]
    app.reset()
    app._open_history()
    app.delete_entry(en.id)
    assert "Trash" in app.hs_msg.value and app.history.list_all()[0] == []


def test_history_pages_and_unreadable_entries(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    en = app.history.list_all()[0][0]
    for _ in range(A.HISTORY_PAGE + 2):  # many entries, copied (cheap) rather than analysed
        app.history.local.copy_entry_from(app.history.local, en) if False else None
    base = app.history.local.entries_dir
    for i in range(A.HISTORY_PAGE + 1):
        d = base / f"2026010{i % 9 + 1}T000000Z-{i:08x}-abcd"
        shutil.copytree(en.path, d)
        data = H._read_json(d / "entry.json")
        data["entry_id"], data["finished_utc"] = d.name, f"2026-01-0{i % 9 + 1}T00:00:{i:02d}"
        (d / "entry.json").write_text(__import__("json").dumps(data))
    (base / "20200101T000000Z-aaaaaaaa-bbbb").mkdir()
    (base / "20200101T000000Z-aaaaaaaa-bbbb" / "entry.json").write_text("{")
    app.reset()
    app._open_history()
    assert len(app.hs_list.children) == A.HISTORY_PAGE and app.hs_more.layout.display == "flex" and "could not be read" in app.hs_bad.value
    app._on_more()
    assert len(app.hs_list.children) == A.HISTORY_PAGE + 2 and app.hs_more.layout.display == "none"


# ------------------------------------------------------------------ language, layout, safeguards
def test_history_confirm_and_drive_texts_exist_in_italian_and_keep_the_answers(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting(), gpu=NO_GPU, language="it")
    analyse(app, synth_clip)
    assert app.screen == "confirm" and "Nessuna GPU" in app.cf_html.value and "Continua con la CPU" in app.cf_cpu.description
    app.set_language("en")
    assert "No GPU: this will be slow" in app.cf_html.value  # the open decision is translated in place
    app.set_language("it")
    app._on_cf_cpu()
    app.reset()
    assert "Le tue analisi" in app.hist_head.value and "Salva la cronologia sul mio Google Drive" in app.drive_btn.description
    app._open_history()
    assert "Analisi salvate" in app.hs_head.value
    app.set_language("en")
    assert "Saved analyses" in app.hs_head.value


def test_new_screens_follow_the_design_system_and_make_no_health_claims(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting(), gpu=NO_GPU)
    analyse(app, synth_clip)
    pages = [app.cf_html.value]
    app._on_cf_cpu()
    app.reset()
    app._open_history()
    pages += [app.hs_head.value, " ".join(getattr(c, "value", "") for r in app.hs_list.children for c in r.children), app.hist_head.value, app.drive_hint.value]
    text = " ".join(pages).lower()
    for banned in ("healthy", "pain score", "diagnos", "normal behaviour", "accuracy of", "validated accuracy:"):
        assert banned not in text, banned
    assert not re.search(r"#(?:f[ef][a-f0-9]{4}|fbf7ec|e7e0cc|c4a|8b5|a0522d)", text)  # no beige/brown decoration
    for b in (app.drive_btn, app.copy_btn, app.hist_all_btn, app.hist_latest_btn, app.cf_open, app.cf_again, app.cf_cpu, app.cf_cancel, app.hs_new, app.hs_more, app.hist_btn):
        assert b.layout.width == "100%"  # full width on a phone


def test_a_layout_whose_display_is_toggled_is_never_shared_between_widgets(tmp_path, synth_clip):
    """ipywidgets Layout objects are widgets: toggling display on one that several widgets share hides all of them (it blanked the whole app once)."""
    from test_app import walk

    app = build(tmp_path, adapter=Counting(), gpu=NO_GPU)
    for step in ("start", "confirm", "history", "results"):
        if step == "confirm":
            analyse(app, synth_clip)
        elif step == "history":
            app._on_cf_cancel()
            app._open_history()
        elif step == "results":
            app.reset()
            app.run_demo()
        shared = {}
        for sc in app.screens.values():
            for x in walk(sc):
                if getattr(x, "layout", None) is not None:
                    shared.setdefault(id(x.layout), []).append(x)
        hidden_shared = [(x.layout.display, len(v)) for v in shared.values() for x in v[:1] if x.layout.display == "none" and len(v) > 1]
        assert hidden_shared == [], (step, hidden_shared)
        assert app.top.layout.display != "none" and app.screens[app.screen].layout.display != "none"


# ------------------------------------------------------------------ storage efficiency and data minimisation (compact by default)
def test_compact_is_the_default_and_the_saved_entry_has_no_media(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    assert app.archive_mode == "compact"
    analyse(app, synth_clip)
    (en,) = app.history.list_all()[0]
    assert en.mode == "compact" and app.screen == "results"
    stored = [p.name for p in en.path.rglob("*") if p.is_file()]
    assert not [n for n in stored if n.endswith((".mp4", ".png", ".html", ".zip"))] and sum(n.endswith(".jpg") for n in stored) == 1
    assert "Compact archive" in app.res_device.value and "only until Colab disconnects" in app.res_device.value  # the live video is temporary, the page says so
    assert app._ann_path().is_file()  # right after analysis the annotated video still exists in the temporary runtime folder
    assert not list((app.root / "history").rglob("*.zip"))  # no ZIP is ever stored


def test_a_saved_analysis_opens_without_a_gpu_and_redraws_the_overlay(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    root, en = app.root, app.history.list_all()[0][0]
    shutil.rmtree(root / "work")  # a new runtime: nothing temporary survives
    app2 = A.App(root, BUILD, Boom(), gpu=NO_GPU, history=H.History(root / "history", lambda mp: None))
    app2.open_entry(en.id)
    assert app2.screen == "results" and app2.opened_entry.id == en.id and not app2.render_errors
    assert (app2.result["run_dir"] / "best_frame_overlay.png").is_file()  # regenerated from the JPEG and the pose table
    assert app2.res_frame.value and "<img" in app2.res_frame.value
    app2.disc_charts.toggle()
    assert app2.disc_charts.loaded and not app2.render_errors


def test_a_full_archive_asks_with_the_exact_size_before_saving(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    app._on_mode()
    assert app.archive_mode == "full" and "Full archive" in app.hist_head.value
    analyse(app, synth_clip)
    assert app.screen == "confirm" and app.pending["kind"] == "save" and not app.busy
    assert app.history.list_all() == ([], [])  # nothing is saved until the person decides
    est = app.pending["estimate"]
    assert est["full"] > est["compact"] and A.human_size(est["full"]) in app.cf_save_full.description and A.human_size(est["compact"]) in app.cf_save_compact.description
    assert app.cf_save_full.layout.display == "flex" and app.cf_cancel.layout.display == "none" and app.cf_open.layout.display == "none"
    app._on_cf_save("full")
    assert app.screen == "results"
    (en,) = app.history.list_all()[0]
    assert en.mode == "full" and abs(en.bytes - est["full"]) < 2048 and "Full archive" in app.res_device.value
    names = set(en.data["files"])
    assert "playback/annotated_h264.mp4" in names and "run/annotated.mp4" not in names  # one annotated video, no duplicate
    assert not any(n.endswith("clip.mp4") or "original" in n for n in names)
    app.history.delete(en.id)
    app.reset()
    app.upload.value = ()
    analyse(app, synth_clip)
    app._on_cf_save("compact")  # choosing compact in the same dialog saves the compact archive
    assert app.history.list_all()[0][0].mode == "compact"


def test_a_page_closed_while_the_full_archive_question_is_open_still_recovers_the_analysis(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    app._on_mode()
    analyse(app, synth_clip)
    assert app.screen == "confirm" and app.history.list_all() == ([], [])
    root = app.root
    app2 = A.App(root, BUILD, Boom(), gpu=GPU, history=H.History(root / "history", lambda mp: None))
    assert [e.mode for e in app2.history.list_all()[0]] == ["compact"] and len(app2.recovered) == 1  # the default is the minimal archive


def test_storage_consumed_by_hamstersense_is_measured_and_shown(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    analyse(app, synth_clip)
    app.reset()
    u = app.history.usage()["local"]
    assert u["entries"] == 1 and u["bytes"] > 0
    assert A.human_size(u["bytes"]) in app.hist_head.value and "Colab" in app.hist_head.value
    app._open_history()
    assert A.human_size(u["bytes"]) in app.hs_head.value


def test_individual_and_bulk_deletion_free_space_and_ask_first(tmp_path, synth_clip):
    app = build(tmp_path, adapter=Counting())
    for _ in range(3):
        analyse(app, synth_clip)
        if app.screen == "confirm":  # the same video again: a separate analysis is made on purpose
            app._on_cf_again()
        app.reset()
        app.upload.value = ()
    assert len(app.history.list_all()[0]) == 3
    app._open_history()
    assert app.hs_clean.box.layout.display == "flex" and app.hs_keep5_btn.layout.display == "none"  # keep-newest-5 only offered with more than 5
    app._ask_cleanup("all")
    assert "Permanently delete all 3" in app.hs_clean_html.value and app.hs_cyes.layout.display == "flex" and app.hs_all_btn.layout.display == "none"
    assert len(app.history.list_all()[0]) == 3  # nothing happens until the person confirms
    app._ask_cleanup(None)
    assert app.hs_cyes.layout.display == "none" and len(app.history.list_all()[0]) == 3
    before = app.history.usage()["local"]["bytes"]
    app._ask_cleanup("all")
    app._do_cleanup()
    assert app.history.list_all() == ([], []) and app.history.usage()["local"]["entries"] == 0 < before
    assert "Deleted 3" in app.hs_msg.value and "freed" in app.hs_msg.value


def test_the_history_card_explains_what_is_kept_in_plain_words_in_both_languages(tmp_path):
    app = build(tmp_path, adapter=Counting())
    app.keep_info.toggle()
    t = app.keep_html.value
    assert "Compact archive" in t and "Not kept: your video, the annotated video" in t and "never stored" in t
    app.set_language("it")
    assert "Archivio compatto" in app.keep_html.value and "Non conserva: il tuo video" in app.keep_html.value

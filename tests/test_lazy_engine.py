"""Lazy inference engine: DeepLabCut and the other heavy inference dependencies are installed and loaded only when a NEW real analysis starts.

Opening the app, browsing the history (local or Google Drive), viewing reports, redrawing overlays and exporting saved analyses must work with DeepLabCut,
PyTorch and every model library absent or forbidden. Synthetic data only; pip, Google Drive and the real model are all replaced (see docs/TESTING.md).
"""

import json
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from test_app import GPU, NO_GPU, FakeEngine, _BlobAdapter, consent, pick
from test_app_history import BUILD, build

pytest.importorskip("ipywidgets")
pytest.importorskip("plotly")

from hamstersense import app as A  # noqa: E402
from hamstersense import colab, engine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

SCENARIO = textwrap.dedent(
    r"""
    import importlib.abc, json, sys
    from pathlib import Path

    BLOCKED = ("deeplabcut", "torch", "torchvision", "torchaudio", "tensorflow", "transformers", "timm", "tensorboard")
    attempts = []

    class Blocker(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name.split(".")[0] in BLOCKED:
                attempts.append(name)
                raise ImportError("forbidden in this test: " + name)

    sys.meta_path.insert(0, Blocker())
    from hamstersense import app as A, colab, history as H
    from hamstersense.engine import Engine

    root = Path(sys.argv[1])
    out = {"steps": []}

    def boom(*a, **k):
        raise AssertionError("the engine must not be installed or loaded")

    BUILD = {"repo_ref": "t", "commit": "c" * 40, "expected_commit": "c" * 40}
    fake = root / "gdrive"
    (fake / "MyDrive").mkdir(parents=True)
    got = []

    def make(rt):
        hist = H.History(rt / "history", lambda mp: None, drive_mount_point=str(fake))
        return A.App(rt, BUILD, None, gpu=colab.gpu_status(), history=hist, engine=Engine(installer=boom, version_getter=boom, importer=boom, torch_importer=boom),
                     downloader=lambda p: (got.append(Path(p)), "colab")[1])

    # runtime 1: a finished (demo) analysis saved to the history, with Drive connected
    a1 = make(root / "rt1")
    a1._on_drive()
    a1.run_demo()
    out["steps"].append("demo")
    eid = a1.history.list_all()[0][0].id

    # startup weight, measured right after the app exists
    out["heavy_after_launch"] = [m for m in ("pandas", "plotly") if m in sys.modules]

    # runtime 2 (a new Colab runtime): only Drive remains. Browse, open, report, charts, overlay, export, delete: no engine.
    a2 = make(root / "rt2")
    a2._on_drive()
    es, bad = a2.history.list_all()
    assert [e.id for e in es] == [eid] and not bad
    out["steps"].append("browse")
    a2._open_history()
    a2.open_entry(eid)
    assert a2.screen == "results" and a2.opened_entry is not None and not a2.render_errors
    out["overlay_regenerated"] = (a2.result["run_dir"] / "best_frame_overlay.png").is_file() or a2.result["run_dir"].joinpath("best_frame.json").is_file()
    a2._on_view_report()
    assert a2.report_open and "Report" in a2.report_view.value
    a2._on_back()
    a2.disc_charts.toggle()
    assert a2.disc_charts.loaded and not a2.render_errors
    out["steps"].append("open+report+charts")
    z = a2.save("zip")
    assert z is not None and Path(z).is_file()
    a2._open_history()
    a2.export_entry(eid)
    assert got and got[-1].suffix == ".zip"
    out["steps"].append("export")
    out["usage"] = a2.history.usage()["drive"]["bytes"] > 0
    a2.delete_entry(eid)
    assert a2.history.list_all() == ([], [])
    out["steps"].append("delete")
    out["attempts"] = attempts
    out["heavy_modules"] = [m for m in sys.modules if m.split(".")[0] in BLOCKED]
    print("RESULT " + json.dumps(out))
    """
)


def test_history_reports_overlays_and_exports_work_with_the_whole_inference_stack_forbidden(tmp_path):
    r = subprocess.run([sys.executable, "-c", SCENARIO, str(tmp_path)], capture_output=True, text=True, timeout=240, cwd=str(ROOT))
    assert r.returncode == 0, (r.stderr or r.stdout)[-3000:]
    out = json.loads(re.search(r"RESULT (.*)", r.stdout).group(1))
    assert out["steps"] == ["demo", "browse", "open+report+charts", "export", "delete"]
    assert out["attempts"] == [] and out["heavy_modules"] == []  # nothing even tried to import DeepLabCut, PyTorch or a model library
    assert out["overlay_regenerated"] and out["usage"]
    assert out["heavy_after_launch"] == [] or set(out["heavy_after_launch"]) <= {"pandas", "plotly"}  # recorded; see the startup test below


def test_startup_imports_stay_light():
    code = ("import sys, hamstersense.app\n"
            "bad = [m for m in ('deeplabcut','torch','torchvision','tensorflow','pandas','plotly','matplotlib','scipy','ipywidgets') if m in sys.modules]\n"
            "print('BAD ' + ','.join(bad))")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=str(ROOT))
    assert r.returncode == 0, r.stderr[-1500:]
    assert re.search(r"BAD (.*)", r.stdout).group(1) == ""  # importing the app loads no model stack and no plotting stack


def test_gpu_detection_at_launch_never_imports_pytorch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)  # an import of torch would now raise ImportError, and be reported as torch_error
    import hamstersense.runtime_info as ri

    monkeypatch.setattr(ri, "_nvidia_smi", lambda: {"name": "Test T4", "driver": "1", "memory": "15 GiB"})
    g = colab.gpu_status()
    assert g["cuda_available"] is True and g["gpu"] == "Test T4" and g["torch_error"] is None and g["source"] == "nvidia-smi"
    monkeypatch.setattr(ri, "_nvidia_smi", lambda: None)
    g = colab.gpu_status()
    assert g["cuda_available"] is False and g["torch_error"] is None and g["source"] == "none"


# ------------------------------------------------------------------ the engine module
def test_the_engine_is_installed_once_and_only_when_missing():
    calls, state = [], {"v": None}

    def installer(req):
        calls.append(req)
        state["v"] = "3.0.3"

    r = engine.ensure_engine(installer, lambda: state["v"], lambda name: object())
    assert calls == [engine.REQUIREMENT] and r == {"installed_now": True, "version": "3.0.3"}
    r = engine.ensure_engine(installer, lambda: state["v"], lambda name: object())  # now present: nothing is installed again
    assert calls == [engine.REQUIREMENT] and r["installed_now"] is False


def test_engine_failures_are_plain_and_mention_the_restart_only_where_it_applies():
    def failing(req):
        raise engine.EngineError("The analysis engine could not be installed. Check the internet connection and try again.")

    with pytest.raises(engine.EngineError, match="internet"):
        engine.ensure_engine(failing, lambda: None, lambda n: object())

    def broken(name):
        raise ImportError("numpy.core.multiarray failed to import")

    state = {"v": None}
    with pytest.raises(engine.EngineError, match="Restart session") as e1:
        engine.ensure_engine(lambda req: state.update(v="3.0.3"), lambda: state["v"], broken)  # imported right after installing: a restart is likely needed
    assert "saved analyses are kept" in str(e1.value)
    with pytest.raises(engine.EngineError, match="could not be loaded") as e2:
        engine.ensure_engine(None, lambda: "3.0.3", broken)
    assert "right after installing" not in str(e2.value)


def test_the_pinned_engine_requirement_matches_pyproject_and_the_adapter():
    text = (ROOT / "pyproject.toml").read_text()
    pin = re.search(r'dlc = \["(deeplabcut==[^"]+)"\]', text).group(1)
    assert engine.REQUIREMENT == pin
    assert re.search(r"deeplabcut", (ROOT / "src" / "hamstersense" / "pose" / "dlc.py").read_text()) and pin.endswith(engine.TESTED_DLC_VERSION)


def test_the_default_installer_pins_the_requirement_and_reports_pip_failures(monkeypatch):
    monkeypatch.delenv("HAMSTERSENSE_DISABLE_ENGINE_INSTALL")
    seen = {}

    class R:
        returncode, stdout, stderr = 1, "", "ERROR: no matching distribution"

    monkeypatch.setattr(engine.subprocess, "run", lambda cmd, **k: (seen.setdefault("cmd", cmd), R)[1])
    with pytest.raises(engine.EngineError, match="no matching distribution"):
        engine.pip_install()
    assert seen["cmd"][:4] == [sys.executable, "-m", "pip", "install"] and seen["cmd"][-1] == engine.REQUIREMENT


def test_the_install_kill_switch_refuses_before_running_pip(monkeypatch):
    monkeypatch.setattr(engine.subprocess, "run", lambda *a, **k: pytest.fail("pip must not run"))
    with pytest.raises(engine.EngineError, match="disabled"):
        engine.pip_install()


# ------------------------------------------------------------------ when the app asks for the engine
@pytest.fixture()
def real_path(monkeypatch):
    """The real-model path (no adapter factory), with the model itself replaced by a pixel stand-in and the engine by a fake."""
    log = []
    monkeypatch.setattr(colab, "_make_adapter", lambda s, gpu, allow_cpu=False: (log.append("analyze"), _BlobAdapter())[1])
    return log


def test_a_new_real_analysis_prepares_the_engine_first_and_exactly_once(tmp_path, synth_clip, real_path):
    eng = FakeEngine(log=real_path)
    app = build(tmp_path, adapter=None, engine=eng)
    consent(app, "top_down_fixed")
    pick(app, synth_clip)
    assert real_path[:3] == ["ensure", "verify", "analyze"] and app.screen == "results" and app.result is not None
    app.reset()
    consent(app, "top_down_fixed")
    pick(app, synth_clip)  # the same video again: the duplicate question comes first and costs no engine work
    assert app.screen == "confirm" and real_path.count("ensure") == 1 and real_path.count("analyze") == 1
    app._on_cf_open()  # opening the saved result is also free of the engine
    assert app.screen == "results" and real_path.count("ensure") == 1


def test_demo_injected_models_history_and_exports_never_touch_the_engine(tmp_path, synth_clip):
    log = []
    app = build(tmp_path, adapter=_BlobAdapter(), engine=FakeEngine(log=log))
    app.run_demo()
    consent(app, "top_down_fixed")
    app.reset()
    app._open_history()
    app.open_entry(app.history.list_all()[0][0].id)
    app.save("zip")
    app.export_entry(app.history.list_all()[0][0].id)
    assert log == []


def test_the_progress_screen_says_the_engine_is_being_set_up(tmp_path, synth_clip, real_path):
    seen = []
    eng = FakeEngine(log=real_path)
    app = build(tmp_path, adapter=None, engine=eng)
    orig = eng.ensure
    eng.ensure = lambda: (seen.append(app.progress.value), orig())[1]
    consent(app, "top_down_fixed")
    pick(app, synth_clip)
    assert "Setting up the analysis engine" in seen[0] and "saved analyses do not need it" in seen[0]
    assert "Setting up the analysis engine" not in app.progress.value  # and the note is gone afterwards


def test_if_pytorch_cannot_use_the_gpu_the_cpu_confirmation_applies_before_any_analysis(tmp_path, synth_clip, real_path):
    app = build(tmp_path, adapter=None, gpu=GPU, engine=FakeEngine(cuda=False, log=real_path))  # nvidia-smi said GPU, PyTorch says no
    consent(app, "top_down_fixed")
    pick(app, synth_clip)
    assert app.screen == "confirm" and app.pending["kind"] == "cpu" and "analyze" not in real_path and not app.busy
    app._on_cf_cpu()
    assert app.screen == "results" and real_path.count("analyze") == 1


def test_an_engine_install_failure_is_explained_and_nothing_saved_is_touched(tmp_path, synth_clip, real_path):
    app = build(tmp_path, adapter=_BlobAdapter())
    consent(app, "top_down_fixed")
    pick(app, synth_clip)
    (saved,) = app.history.list_all()[0]
    app.reset()
    app.adapter_factory = None
    app.engine = FakeEngine(fail=engine.EngineError("pip said no. Check the internet connection."), log=real_path)
    other = synth_clip.with_name("other.mp4")
    other.write_bytes(synth_clip.read_bytes() + b"x")  # a different file (different SHA-256): a new analysis
    app.upload.value = ()
    consent(app, "top_down_fixed")
    pick(app, other)
    assert app.screen == "upload" and "could not be prepared" in app.error.value and not app.busy and "analyze" not in real_path
    assert [e.id for e in app.history.list_all()[0]] == [saved.id]  # the history is untouched and still opens
    app.open_entry(saved.id)
    assert app.screen == "results"


def test_the_launch_notebook_installs_no_inference_extra_and_the_docs_say_when_it_is_installed():
    nb = (ROOT / "notebooks" / "01_pose_poc.ipynb").read_text()
    assert "[notebook]" in nb and "[dlc" not in nb
    doc = (ROOT / "docs" / "COLAB.md").read_text()
    assert "only when a new analysis starts" in doc and "docs/HISTORY.md" in doc

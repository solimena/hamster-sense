"""Static and dry-execution checks of the expert notebook.

DRY EXECUTION is not a Colab run: no Colab, no GPU, no model weights, no network, no real recording. The `google.colab`
module is replaced by a stub; the real DeepLabCut adapter is replaced by the synthetic adapter. Whether the notebook
works inside Colab with the real model is NOT TESTED here (docs/TESTING.md).
"""

import ast
import json
import shutil
import sys
import types
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "02_expert_annotation_validation.ipynb"


def load():
    nb = json.loads(NB.read_text())
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    return nb, code, md


def test_notebook_static_properties():
    nb, code, md = load()
    assert nb["nbformat"] == 4
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in nb["cells"] if c["cell_type"] == "code")
    for src in code:
        ast.parse(src)  # valid Python; no shell/IPython magics
        assert not any(line.lstrip().startswith(("!", "%")) for line in src.splitlines())
    allsrc = "\n".join(code)
    text = json.dumps(nb)
    assert "EXPECTED_COMMIT" in allsrc and "refs/pull/3/head" in allsrc and "check=True" in allsrc
    assert allsrc.count("#@param") >= 12 and "files.upload" in allsrc
    assert "REAL RUN STATUS: PENDING" in md and "No scientific validation is claimed" in md
    assert "signature inspection only" in md.lower() and "not runtime-tested" in md.lower()
    assert "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse" in md
    assert "Apache-2.0" in md and "not** covered by the Apache license" in md
    assert "hosted by Google" in md and "never changes the predictions" in md
    assert "hobby use is not assumed to be allowed" in md and "docs/COLAB.md" in md
    assert 'CAMERA_VIEW = "unknown"' in allsrc and 'WEIGHTS_AUTHORIZATION = "none selected"' in allsrc
    assert "DEMO_MODE = False" in allsrc and "HOSTED_PROCESSING_ACK = False" in allsrc
    assert "ZIP_INCLUDE_ORIGINAL_VIDEO = False" in allsrc and "REPORT_INCLUDE_REVIEW_FRAMES = False" in allsrc
    assert "RUN_EVALUATION = False" in allsrc and "NOT_EVALUATED" in allsrc
    assert "confirm" in allsrc.lower() and "NEVER confirmed automatically" in allsrc
    assert "VIEW_THRESHOLD" in allsrc and "EVALUATION_ACCEPT_THRESHOLD" in allsrc  # separate thresholds
    assert "raise" in code[4]  # a failed analysis stops Run All
    assert "predictions" not in code[6].lower().replace("predicted keypoints are hidden", "")  # annotation cell shows none
    assert "hugging" not in allsrc.lower()


def _stub_colab(monkeypatch, tmp_path, video):
    files = types.ModuleType("google.colab.files")
    calls = {"upload": 0, "download": []}

    def upload():
        calls["upload"] += 1
        shutil.copy(video, Path.cwd() / "myclip.mp4")
        side = Path(str(video) + ".synthetic.json")
        if side.exists():  # the synthetic stand-in adapter needs its sidecar next to the final upload location
            shutil.copy(side, Path.cwd() / "uploads" / "myclip.mp4.synthetic.json")
        return {"myclip.mp4": b""}

    files.upload = upload
    files.download = lambda p: calls["download"].append(Path(p).name)
    colab = types.ModuleType("google.colab")
    colab.files = files
    google = types.ModuleType("google")
    google.colab = colab
    for name, mod in (("google", google), ("google.colab", colab), ("google.colab.files", files)):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def _execute(code, ns, upto=None, skip_install=True):
    for i, src in enumerate(code):
        if upto is not None and i >= upto:
            break
        if i == 1 and skip_install:  # no git / pip in tests: keep sh() and constants only
            head = src.split("ROOT = ")[0]
            exec(compile(head, "<cell2-head>", "exec"), ns)
            ns["ROOT"] = ns["TEST_ROOT"]
            ns["COMMIT"] = "c" * 40
            continue
        exec(compile(src, f"<cell{i + 1}>", "exec"), ns)


def _form(code, **over):
    s = code[0]
    for k, v in over.items():
        import re

        s, n = re.subn(rf"^{k} = .*?(?=\s+#@param|$)", f"{k} = {v!r}", s, flags=re.M)
        assert n == 1, k
    return s


def test_demo_mode_runs_every_cell_end_to_end(monkeypatch, tmp_path):
    _, code, _ = load()
    calls = _stub_colab(monkeypatch, tmp_path, tmp_path / "unused.mp4")
    monkeypatch.chdir(tmp_path)
    code = [_form(code, DEMO_MODE=True, CAMERA_VIEW="top_down_fixed", SESSION_ID="demo-1")] + code[1:]
    ns = {"TEST_ROOT": tmp_path}
    monkeypatch.setitem(sys.modules, "plotly.io", sys.modules.get("plotly.io") or __import__("plotly.io").io)
    _execute(code, ns)
    run = ns["RUN"]
    assert (run / "provenance_notebook.json").is_file() and ns["RESULT"]["annotation_tool"].is_file()
    prov = json.loads((run / "provenance_notebook.json").read_text())
    assert prov["commit"] == "c" * 40 and prov["settings"]["demo_mode"] is True and prov["weights_authorization"]["verified"] is False
    assert ns["PROVENANCE"]["packages"]["hamstersense"]
    if __import__("hamstersense.media", fromlist=["x"]).find_ffmpeg():
        assert ns["RESULT"]["original_playback"] and ns["RESULT"]["annotated_playback"]  # H.264 copies for the browser
    assert ns["EXPORTS"]["report"].is_file() and ns["EXPORTS"]["bundle"].is_file()
    assert calls["upload"] == 0  # demo needs no upload
    # the stub makes in_colab() true: the tool, raw frames, report and ZIP are offered for download; the original video is not
    assert calls["download"] == ["annotation_tool.html", "independent_frames_raw.zip", "hamstersense_report_demo-1.html", "hamstersense_demo-1.zip"]
    assert ns["EVALUATION_PATH"] is None  # evaluation skipped -> NOT_EVALUATED


def test_non_demo_flow_with_stubbed_upload_and_adapter(monkeypatch, tmp_path, synth_clip):
    """Real-mode control flow (upload, authorization, hosted-processing ack, GPU check) with the synthetic adapter swapped in."""
    _, code, _ = load()
    calls = _stub_colab(monkeypatch, tmp_path, synth_clip)
    monkeypatch.chdir(tmp_path)
    form = _form(code, CAMERA_VIEW="top_down_fixed", SESSION_ID="s-real", WEIGHTS_AUTHORIZATION="academic-noncommercial", HOSTED_PROCESSING_ACK=True)
    code = [form] + code[1:]
    from hamstersense import colab as c

    monkeypatch.setattr(c, "_make_adapter", lambda s, gpu, allow_cpu=False: __import__("hamstersense.pose.synthetic", fromlist=["x"]).SyntheticAdapter())
    # check-upstream is a signature inspection of the real package: not available here, so cell 3 is exercised up to it
    code[2] = code[2].replace("    from hamstersense.pose.dlc import check_upstream_api   # signature inspection only: not a runtime test\n    print(json.dumps(check_upstream_api(), indent=2))\n", "    pass\n")
    ns = {"TEST_ROOT": tmp_path}
    _execute(code, ns)
    assert calls["upload"] == 1 and ns["VIDEO"].name == "myclip.mp4"
    meta = json.loads((ns["RUN"] / "metadata.json").read_text())
    assert meta["camera_view"]["declared"] == "top_down_fixed" and meta["independent_sample"]["n"] == 20
    assert ns["colab"].gpu_status()["cuda_available"] in (True, False)


@pytest.mark.parametrize("over,msg", [
    ({"HOSTED_PROCESSING_ACK": False, "WEIGHTS_AUTHORIZATION": "academic-noncommercial"}, "hosted"),
    ({"HOSTED_PROCESSING_ACK": True, "WEIGHTS_AUTHORIZATION": "none selected"}, "authorization"),
])
def test_settings_gate_fails_fast_before_install(over, msg):
    _, code, _ = load()
    with pytest.raises(AssertionError, match=msg):
        exec(compile(_form(code, **over), "<cell1>", "exec"), {})


def test_failed_analysis_stops_and_leaves_no_stale_outputs(monkeypatch, tmp_path):
    _, code, _ = load()
    _stub_colab(monkeypatch, tmp_path, tmp_path / "x.mp4")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "bad.mp4").write_bytes(b"junk" * 20)
    code = [_form(code, DEMO_MODE=True, SESSION_ID="demo-2", CAMERA_VIEW="top_down_fixed")] + code[1:]
    ns = {"TEST_ROOT": tmp_path}
    _execute(code, ns, upto=4)  # through the upload cell (demo: skipped)
    stale = tmp_path / "work" / "demo-2" / "run"
    stale.mkdir(parents=True, exist_ok=True)
    (stale / "pose.csv").write_text("stale")
    ns["VIDEO"] = tmp_path / "bad.mp4"
    ns["SETTINGS"] = ns["colab"].Settings(camera_view="top_down_fixed", session_id="demo-2", demo_mode=False,
                                          hosted_processing_ack=True, weights_authorization="academic-noncommercial")
    ns["colab"]._make_adapter = lambda s, gpu, allow_cpu=False: __import__("hamstersense.pose.synthetic", fromlist=["x"]).SyntheticAdapter()
    from hamstersense.io.video import VideoError

    with pytest.raises(VideoError):
        exec(compile(code[4], "<cell5>", "exec"), ns)
    assert not (tmp_path / "work" / "demo-2" / "run").exists()  # stale outputs are gone, nothing new written


def test_evaluation_cell_without_flag_reports_not_evaluated(monkeypatch, tmp_path, capsys):
    _, code, _ = load()
    _stub_colab(monkeypatch, tmp_path, tmp_path / "x.mp4")
    ns = {}
    exec(compile(code[7], "<cell8>", "exec"), ns)
    assert "NOT_EVALUATED" in capsys.readouterr().out and ns["EVALUATION_PATH"] is None

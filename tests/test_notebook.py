"""Static and dry-execution checks of notebooks/01_pose_poc.ipynb (no Colab, no model, no network)."""

import ast
import json
import shutil
import subprocess
from pathlib import Path

import pytest

NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_pose_poc.ipynb"


def cells():
    nb = json.loads(NB.read_text())
    return nb, [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_static_properties():
    nb, code = cells()
    assert nb["nbformat"] == 4
    assert all(c["outputs"] == [] and c["execution_count"] is None for c in nb["cells"] if c["cell_type"] == "code")
    for src in code:
        ast.parse(src)  # valid Python, no shell/IPython magics
        assert not any(line.lstrip().startswith(("!", "%")) for line in src.splitlines())
    allsrc = "\n".join(code)
    text = json.dumps(nb)
    assert allsrc.count("check=True") >= 1 and "EXPECTED_COMMIT" in allsrc and "refs/pull/3/head" in allsrc
    assert "files.upload" in allsrc and "ACCEPT_WEIGHT_LICENSE_TERMS" in allsrc
    assert "REAL RUN STATUS: PENDING" in text and "No scientific validation is claimed" in text
    assert "signature inspection only" in text.lower() and "not runtime-tested" in text.lower()
    assert "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse" in text
    assert "Apache-2.0" in text and "not** covered by the Apache license" in text
    assert "zero_detections" in allsrc and "ZERO DETECTIONS" in allsrc
    assert 'CAMERA_VIEW = "unknown"' in allsrc and '"--camera-view", CAMERA_VIEW' in allsrc
    assert allsrc.index('"sample-frames"') < allsrc.index('"run", "--video"')  # sample declared before inference
    assert "shutil.rmtree(RUN" in allsrc  # stale outputs removed before inference
    assert "st_mtime >= t0" in allsrc  # freshness asserted


def _run(namespace, src):
    exec(compile(src, "<cell>", "exec"), namespace)  # noqa: S102 (trusted repository file)


def test_notebook_flow_dry_execution_and_fail_fast(synth_clip, tmp_path):
    _, code = cells()
    cfg, setup, _prov, _upload, sample, run, smoke, _dl = code
    ns = {}
    _run(ns, cfg.replace("ACCEPT_WEIGHT_LICENSE_TERMS = False", "ACCEPT_WEIGHT_LICENSE_TERMS = True")
         .replace('CAMERA_VIEW = "unknown"', 'CAMERA_VIEW = "top_down_fixed"'))
    helpers = setup.split("ROOT = ")[0]  # imports + sh() only: no git, no pip
    _run(ns, helpers)
    ns["ROOT"] = tmp_path
    ns["PROVENANCE"] = {"note": "dry run"}
    vid = tmp_path / "clip.mp4"
    shutil.copy(synth_clip, vid)
    shutil.copy(str(synth_clip) + ".synthetic.json", str(vid) + ".synthetic.json")
    ns["VIDEO"] = vid
    _run(ns, sample)
    assert json.loads((ns["WORK"] / "sample.json").read_text())["model_independent"] is True
    stale = ns["WORK"] / "run"
    stale.mkdir(parents=True)
    (stale / "pose.csv").write_text("stale")
    _run(ns, run.replace('"dlc-superanimal-topviewmouse"', '"synthetic"'))  # swap model; flow unchanged
    assert (ns["WORK"] / "run" / "provenance_notebook.json").is_file()
    assert (ns["WORK"] / "run" / "pose.csv").read_text() != "stale"
    _run(ns, smoke)

    # fail fast: a broken input must raise, never leave stale outputs behind
    (tmp_path / "bad.mp4").write_bytes(b"junk" * 20)
    ns["VIDEO"] = tmp_path / "bad.mp4"
    with pytest.raises(subprocess.CalledProcessError):
        _run(ns, run.replace('"dlc-superanimal-topviewmouse"', '"synthetic"'))
    assert not (ns["WORK"] / "run").exists()


def test_check_upstream_cell_fails_fast_without_deeplabcut(tmp_path):
    import importlib.util

    if importlib.util.find_spec("deeplabcut"):
        pytest.skip("deeplabcut is installed here; this test covers the not-installed case")
    _, code = cells()
    ns = {}
    _run(ns, code[1].split("ROOT = ")[0])
    with pytest.raises(subprocess.CalledProcessError):
        _run(ns, 'sh(sys.executable, "-m", "hamstersense", "check-upstream")')

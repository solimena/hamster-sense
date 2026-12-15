import csv
import json
import subprocess
import sys

import pytest

from hamstersense import cli
from hamstersense.pose import dlc


def test_synthetic_demo_and_evaluate_flow(tmp_path, capsys):
    assert cli.main(["synthetic-demo", "--out", str(tmp_path / "d")]) == 0
    run = tmp_path / "d" / "run"
    assert (run / "pose.csv").is_file()
    # annotation template from the run's review frames
    tpl = tmp_path / "tpl.csv"
    assert cli.main(["annotation-template", "--review-index", str(run / "review_frames" / "index.csv"),
                     "--session-id", "synthetic-demo", "--split", "heldout", "--out", str(tpl)]) == 0  # fmt: skip
    assert len(list(csv.DictReader(open(tpl)))) == 20 * 5
    # evaluating without annotations -> NOT_EVALUATED, no numbers
    ev = tmp_path / "ev"
    assert cli.main(["evaluate", "--predictions", str(run / "pose.csv"), "--mapping", "synthetic", "--out", str(ev)]) == 0
    rep = json.loads((ev / "evaluation.json").read_text())
    assert rep["status"] == "NOT_EVALUATED" and "groups" not in rep
    assert "NOT_EVALUATED" in (ev / "evaluation.md").read_text()
    # blank template also -> NOT_EVALUATED
    assert cli.main(["evaluate", "--predictions", str(run / "pose.csv"), "--annotations", str(tpl),
                     "--mapping", "synthetic", "--out", str(ev)]) == 0  # fmt: skip
    assert json.loads((ev / "evaluation.json").read_text())["status"] == "NOT_EVALUATED"


def test_run_invalid_video_exit_code(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 40)
    rc = cli.main(["run", "--video", str(bad), "--out", str(tmp_path / "o"), "--adapter", "synthetic"])
    assert rc == 2 and "invalid input video" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_run_dlc_without_dependency_exit_code(synth_clip, tmp_path, monkeypatch, capsys):
    def boom(name):
        raise ImportError("no module")

    monkeypatch.setattr(dlc.importlib, "import_module", boom)
    rc = cli.main(["run", "--video", str(synth_clip), "--out", str(tmp_path / "o"),
                   "--adapter", "dlc-superanimal-topviewmouse", "--camera-view", "top_down_fixed"])  # fmt: skip
    assert rc == 3 and "hamstersense[dlc]" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_check_upstream_not_installed(monkeypatch, capsys):
    def boom(name):
        raise ImportError("no module")

    monkeypatch.setattr(dlc.importlib, "import_module", boom)
    assert cli.main(["check-upstream"]) == 3


def test_python_dash_m_entry(tmp_path):
    r = subprocess.run([sys.executable, "-m", "hamstersense", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "not a diagnostic tool" in r.stdout

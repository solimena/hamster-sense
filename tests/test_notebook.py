"""The default notebook (notebooks/01_pose_poc.ipynb): one hidden launch cell; static checks and a dry execution.

Dry execution != a Colab run: git/pip are faked, the DeepLabCut model is never started, `google.colab` is absent. What happens in real Colab
(install time, widget rendering, FileUpload behaviour with large files, ffmpeg version) is NOT TESTED here.
"""

import ast
import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "01_pose_poc.ipynb"


def load():
    nb = json.loads(NB.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown")
    return nb, code, md


def test_notebook_is_one_hidden_launch_cell():
    nb, code, md = load()
    assert len(code) == 1 and len(nb["cells"]) == 2  # intro + the single launch cell
    cell = code[0]
    src = "".join(cell["source"])
    ast.parse(src)
    assert cell["outputs"] == [] and cell["execution_count"] is None
    assert cell["metadata"]["cellView"] == "form" and src.splitlines()[0].startswith("#@title") and '{ display-mode: "form" }' in src.splitlines()[0]  # code hidden in Colab
    assert cell["metadata"]["jupyter"]["source_hidden"] is True
    assert not any(line.lstrip().startswith(("!", "%")) for line in src.splitlines())
    assert "#@param" not in src  # no form fields: nothing for the user to fill in before the app
    assert len(src.splitlines()) < 50  # the launcher is tiny; all logic lives in the tested package
    assert "files.upload" not in src and "import google" not in src


def test_launch_cell_has_no_technical_parameters():
    _, code, md = load()
    src = "".join(code[0]["source"])
    for tech in ("THRESHOLD", "SEED", "SESSION_ID", "SAMPLE", "ACCEPT", "CAMERA", "AUTHORIZATION", "confidence", "hrnet", "ZIP", "REPORT"):
        assert tech.lower() not in src.lower(), tech
    for tech in ("threshold", "seed", "session id"):
        assert tech not in md.lower()
    assert "hamstersense.app" in src.replace("from hamstersense import app", "hamstersense.app") and "app.launch(" in src


def test_launch_cell_pins_a_reviewed_commit_and_states_status_honestly():
    _, code, md = load()
    src = "".join(code[0]["source"])
    sha = re.search(r'REVIEWED_COMMIT = "([0-9a-f]{40})"', src)
    assert sha, "REVIEWED_COMMIT must be a full 40-hex commit SHA"
    assert f'checkout", "--force", REVIEWED_COMMIT' in src and "rev-parse" in src and "does not match the reviewed version" in src
    git = shutil.which("git")
    if git and (ROOT / ".git").exists():
        have = subprocess.run([git, "-C", str(ROOT), "cat-file", "-e", f"{sha.group(1)}^{{commit}}"], capture_output=True).returncode == 0
        if not have:
            pytest.skip("pinned commit not present in this checkout (shallow clone): pin existence NOT CHECKED")
        # the pinned code version must contain the app the cell launches, and be an ancestor of HEAD
        files = subprocess.run([git, "-C", str(ROOT), "ls-tree", "-r", "--name-only", sha.group(1)], capture_output=True, text=True).stdout.split()
        assert "src/hamstersense/app.py" in files and "src/hamstersense/colab.py" in files
        assert subprocess.run([git, "-C", str(ROOT), "merge-base", "--is-ancestor", sha.group(1), "HEAD"]).returncode == 0
    assert "not yet run in Colab" in md and "not a health check" in md and "Google's Colab servers" in md and "Apache-2.0" in md
    assert "expert" in md.lower() and "02_expert_annotation_validation.ipynb" in md


def PINNED():
    return re.search(r'REVIEWED_COMMIT = "([0-9a-f]{40})"', "".join(load()[1][0]["source"])).group(1)


class _Handle:
    def __init__(self, log):
        self.log = log

    def update(self, obj):
        self.log.append(getattr(obj, "data", obj))


def _dry_env(monkeypatch, tmp_path, fail=None):
    """Run the cell with git/pip faked; shown HTML is captured instead of printed."""
    shown = []
    import IPython.display as ipd

    def fake_display(obj=None, display_id=None, **kw):
        shown.append(getattr(obj, "data", obj))
        return _Handle(shown) if display_id else None

    monkeypatch.setattr(ipd, "display", fake_display)
    real_run = subprocess.run
    calls = []

    def fake_run(cmd, *a, **k):
        cmd = [str(c) for c in cmd]
        if cmd[0] == "git" or (len(cmd) > 2 and cmd[1:3] == ["-m", "pip"]):
            calls.append(cmd)
            if fail and fail in " ".join(cmd):
                return types.SimpleNamespace(returncode=1, stdout="", stderr="simulated failure: " + fail)
            out = PINNED() if "rev-parse" in cmd else ""
            return types.SimpleNamespace(returncode=0, stdout=out, stderr="")
        return real_run(cmd, *a, **k)

    monkeypatch.setattr(subprocess, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    return shown, calls


def test_launch_cell_dry_run_builds_the_app_with_provenance(monkeypatch, tmp_path):
    shown, calls = _dry_env(monkeypatch, tmp_path)
    _, code, _ = load()
    src = "".join(code[0]["source"])
    sha = re.search(r'REVIEWED_COMMIT = "([0-9a-f]{40})"', src).group(1)
    ns = {}
    exec(compile(src, "<launch-cell>", "exec"), ns)
    app = ns["APP"]
    assert app is not None and app.build == {"repo_ref": "refs/pull/3/head", "commit": sha, "expected_commit": sha}
    flat = [" ".join(c) for c in calls]
    assert any("fetch --depth 1 origin " + sha in c for c in flat) and any("checkout --force " + sha in c for c in flat)
    assert any("pip install -q -e" in c and "[notebook]" in c and "dlc" not in c for c in flat)  # the launch install is light; DeepLabCut comes later, on demand
    assert any("Setting things up" in str(x) for x in shown)  # the user sees what is happening while it installs
    app.run_demo()  # then the demo works end to end
    assert app.result is not None and app.results_shown and app.error.value == ""


@pytest.mark.parametrize("fail", ["clone", "pip"])
def test_setup_failure_is_a_friendly_card_not_a_traceback(monkeypatch, tmp_path, fail):
    shown, calls = _dry_env(monkeypatch, tmp_path, fail=fail)
    _, code, _ = load()
    ns = {}
    exec(compile("".join(code[0]["source"]), "<launch-cell>", "exec"), ns)
    assert ns["APP"] is None
    text = " ".join(str(x) for x in shown)
    assert "Setup didn't finish" in text and "Restart session" in text and "Technical details" in text and "simulated failure" in text
    assert "Traceback" not in text.split("<details")[0]


def test_no_notebook_outputs_or_user_data_are_committed():
    for p in (ROOT / "notebooks").glob("*.ipynb"):
        nb = json.loads(p.read_text())
        assert all(c.get("outputs", []) == [] and c.get("execution_count") is None for c in nb["cells"] if c["cell_type"] == "code"), p.name

import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = (".mp4", ".mov", ".avi", ".mkv", ".h5", ".hdf5", ".pt", ".pth", ".onnx", ".ckpt", ".npy", ".npz", ".png", ".jpg")


def _tracked():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    out = subprocess.run(["git", "-C", str(ROOT), "ls-files", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout.split()  # fmt: skip
    return out


def test_no_media_weights_or_results_in_repo():
    bad = [f for f in _tracked() if f.lower().endswith(FORBIDDEN)]
    assert bad == []


def test_notebook_is_clean_and_marks_real_run_pending():
    nb = json.loads((ROOT / "notebooks" / "01_pose_poc.ipynb").read_text())
    assert nb["nbformat"] == 4
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    text = json.dumps(nb)
    assert "REAL RUN STATUS: PENDING" in text
    assert "files.upload" in text  # user-selected upload only
    assert "non-commercial" in text.lower()


def test_package_has_no_clinical_claim_strings():
    banned = ("healthy", "pain score", "diagnos")
    for f in (ROOT / "src").rglob("*.py"):
        low = f.read_text().lower()
        for b in banned:
            if b in low:
                # only allowed inside explicit negations/disclaimers
                for line in low.splitlines():
                    if b in line:
                        assert any(n in line for n in ("not ", "no ", "never", "without", "nor ", "neither")), (f, line)

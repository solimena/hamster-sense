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


def test_apache_license_for_code_only_and_weights_kept_separate():
    lic = (ROOT / "LICENSE").read_text()
    assert "Apache License" in lic and "Version 2.0, January 2004" in lic and len(lic) == 11358
    py = (ROOT / "pyproject.toml").read_text()
    assert 'license = "Apache-2.0"' in py and 'license-files = ["LICENSE"]' in py
    readme = (ROOT / "README.md").read_text()
    deps = (ROOT / "docs" / "DEPENDENCIES.md").read_text()
    url = "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse"
    for text in (readme, deps):
        assert url in text and "Apache-2.0" in text and "non-commercial" in text
        assert "does not say whether private or hobby use" in text
        assert "never redistributed" in text.lower() or "never committed" in text.lower()
    assert "not covered by that license" in readme and "not** covered by Apache-2.0" in deps
    from hamstersense.pose.dlc import LICENSE_NOTE, MODEL_CARD_URL

    assert MODEL_CARD_URL == url and "NOT covered by the HamsterSense Apache-2.0" in LICENSE_NOTE
    assert "private/hobby use" in LICENSE_NOTE


def test_landmark_doc_is_marked_unconfirmed():
    doc = (ROOT / "docs" / "LANDMARKS.md").read_text()
    assert "PROPOSED, NOT CONFIRMED" in doc and "left_ear_base" in doc and "tail_base" in doc


def test_no_scientific_validation_claim_in_docs():
    for f in ("README.md", "docs/PILOT_PROTOCOL.md"):
        assert "no scientific validation is claimed" in (ROOT / f).read_text().lower()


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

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


# The only approved exception: synthetic-UI documentation screenshots (PR #3, round 7).
# Exact directory, direct children only, .png only, bounded count/size. Everything else stays forbidden.
EVIDENCE_DIR = "docs/evidence/ui-round7/"
EVIDENCE_MAX_FILES = 40
EVIDENCE_MAX_BYTES = 1_500_000
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _is_approved_evidence(path: str) -> bool:
    return path.startswith(EVIDENCE_DIR) and "/" not in path[len(EVIDENCE_DIR):] and path.lower().endswith(".png")


def forbidden_files(files):
    return [f for f in files if f.lower().endswith(FORBIDDEN) and not _is_approved_evidence(f)]


def test_no_media_weights_or_results_in_repo():
    assert forbidden_files(_tracked()) == []


def test_evidence_exception_is_narrowly_scoped():
    # Other media/weights/results are still rejected, even next to or under the approved directory.
    assert forbidden_files([EVIDENCE_DIR + "a.png"]) == []
    for bad in (
        "docs/evidence/other/a.png",
        "docs/a.png",
        "a.png",
        EVIDENCE_DIR + "sub/a.png",
        EVIDENCE_DIR + "a.jpg",
        EVIDENCE_DIR + "clip.mp4",
        EVIDENCE_DIR + "model.pt",
        EVIDENCE_DIR + "weights.h5",
        EVIDENCE_DIR + "result.npy",
        "docs/evidence/ui-round7-extra/a.png",
    ):
        assert forbidden_files([bad]) == [bad], bad


def test_approved_evidence_files_are_real_small_pngs():
    files = [f for f in _tracked() if f.startswith(EVIDENCE_DIR)]
    assert len(files) <= EVIDENCE_MAX_FILES + 1  # PNGs plus README.md
    for f in files:
        assert f.endswith((".png", "README.md")), f
        if f.endswith(".png"):
            data = (ROOT / f).read_bytes()
            assert data.startswith(PNG_MAGIC), f
            assert len(data) <= EVIDENCE_MAX_BYTES, (f, len(data))
    assert sum(f.endswith(".png") for f in files) <= EVIDENCE_MAX_FILES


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


def test_gitignore_covers_generated_user_artifacts():
    ig = (ROOT / ".gitignore").read_text().splitlines()
    for pat in ("/work/", "/reports/", "/uploads/", "*.zip", "hamstersense_report_*.html", "annotation_tool*.html", "independent_frames/", "*.mp4", "*.mov"):
        assert pat in ig, pat


def test_docs_are_synchronized_with_the_implemented_protocol():
    val = (ROOT / "docs" / "VALIDATION.md").read_text()
    assert "20 per clip, spanning motion" not in val and "predeclared, model-independent sample" in val and "model_informed" in val
    colab = (ROOT / "docs" / "COLAB.md").read_text()
    for needle in ("hosted by Google", "not verified", "Pinning a release after merge", "REVIEWED_COMMIT", "has not been run in Colab",
                   "chart threshold", "NOT_EVALUATED", "never confirms a mapping", "input_conversion.json", "expert workflow"):
        assert needle in colab, needle
    testing = (ROOT / "docs" / "TESTING.md").read_text()
    assert "NOT RUN" in testing and "Notebook dry execution" in testing and "Synthetic integration tests" in testing
    readme = (ROOT / "README.md").read_text()
    assert "colab.research.google.com/github/solimena/hamster-sense" in readme and "Google's hosted Colab runtime" in readme
    assert "have not been run yet" in readme


def test_notebook_extra_and_ci_pins_cover_dashboard_dependencies():
    py = (ROOT / "pyproject.toml").read_text()
    assert "notebook = [" in py and "plotly" in py and "ipywidgets" in py and "annotate/*.html" in py
    ci = (ROOT / "requirements-ci.txt").read_text()
    for pkg in ("plotly==", "ipywidgets==", "ipython=="):
        assert pkg in ci

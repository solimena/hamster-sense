"""The heavy inference engine (DeepLabCut, PyTorch and the model stack) is installed and loaded only when a NEW real analysis is requested.

Why: opening HamsterSense, browsing the history (local or Google Drive), viewing reports, redrawing overlays and exporting saved analyses never need a pose
model. Installing it at launch would cost minutes and gigabytes for nothing. So the launch notebook installs only the light ``notebook`` extra, and this
module installs the pinned engine the first time a real analysis starts.

Nothing here runs at import time, nothing here imports ``deeplabcut`` or ``torch`` until ``ensure_engine`` / ``verify_gpu`` is called, and the only
network use is ``pip`` talking to the package index (the same install the launch cell used to do unconditionally). Model weights are downloaded later,
by DeepLabCut itself, exactly as before. Video is never uploaded anywhere.

Not verified in a real Colab runtime (no Colab here): installing DeepLabCut into a kernel that already imported numpy/pandas can leave the process in a
state that needs *Runtime > Restart session*. That case is detected where it can be (the import after installing fails) and reported in plain words; the
saved history is unaffected.
"""

from __future__ import annotations

import importlib
import importlib.metadata as md
import os
import subprocess
import sys
from typing import Callable

from hamstersense.pose.dlc import TESTED_DLC_VERSION

PACKAGE = "deeplabcut"
REQUIREMENT = f"{PACKAGE}=={TESTED_DLC_VERSION}"  # the version whose API was verified; kept equal to pyproject's ``dlc`` extra by a test
INSTALL_TIMEOUT_S = 3600


class EngineError(Exception):
    """The inference engine could not be installed or loaded. The message is plain language and says what to do."""


def installed_version() -> str | None:
    """Installed DeepLabCut version from package metadata. Imports nothing."""
    try:
        return md.version(PACKAGE)
    except md.PackageNotFoundError:
        return None


def pip_install(requirement: str = REQUIREMENT) -> None:
    """Default installer: ``pip install`` of the pinned requirement into this interpreter. Raises EngineError with the tail of pip's output on failure."""
    if os.environ.get("HAMSTERSENSE_DISABLE_ENGINE_INSTALL"):  # set by the test suite so that no test can ever install packages; also usable by an administrator
        raise EngineError("Installing the analysis engine is disabled in this environment (HAMSTERSENSE_DISABLE_ENGINE_INSTALL).")
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", requirement], capture_output=True, text=True, timeout=INSTALL_TIMEOUT_S)
    if r.returncode:
        raise EngineError("The analysis engine could not be installed. Check the internet connection and try again. Technical details: " + ((r.stderr or r.stdout)[-600:] or f"pip exited with {r.returncode}"))


def ensure_engine(installer: Callable[[str], None] | None = None, version_getter: Callable[[], str | None] = installed_version,
                  importer: Callable[[str], object] = importlib.import_module) -> dict:
    """Make sure DeepLabCut is installed and importable. Returns {"installed_now": bool, "version": str}.

    Already installed: nothing is installed. Missing: the pinned requirement is installed once. Either way the package is imported here, so a broken or
    half-installed engine fails now, with a clear message, instead of in the middle of an analysis.
    """
    installed_now = False
    if version_getter() is None:
        (installer or pip_install)(REQUIREMENT)
        importlib.invalidate_caches()
        installed_now = True
        if version_getter() is None:
            raise EngineError("The analysis engine was installed but is not visible to this session. Choose Runtime > Restart session, then press ▶ again. Your saved analyses are kept.")
    try:
        importer(PACKAGE)
    except Exception as ex:  # noqa: BLE001 - heavy dependency failures take many forms
        raise EngineError("The analysis engine is installed but could not be loaded"
                          + (" right after installing; this session probably needs a restart (Runtime > Restart session, then press ▶ again). Your saved analyses are kept." if installed_now
                             else ". Choose Runtime > Restart session and press ▶ again.")
                          + f" Technical details: {type(ex).__name__}: {ex}") from ex
    return {"installed_now": installed_now, "version": version_getter()}


def verify_gpu(gpu: dict, torch_importer: Callable[[], object] | None = None) -> dict:
    """Confirm GPU availability with PyTorch itself (imported only now, after the engine is ready). Returns an updated copy of ``gpu``.

    The start screen's GPU indicator comes from ``nvidia-smi`` (no PyTorch import at launch); this is the authoritative check before inference. If PyTorch
    cannot use the GPU, ``cuda_available`` becomes False so the CPU confirmation applies: there is never a silent CPU fallback.
    """
    out = dict(gpu)
    try:
        torch = (torch_importer or (lambda: importlib.import_module("torch")))()
        ok = bool(torch.cuda.is_available())
        out.update(cuda_available=ok, gpu=torch.cuda.get_device_name(0) if ok else None, torch_error=None, source="torch")
    except Exception as ex:  # noqa: BLE001
        out.update(cuda_available=False, gpu=None, torch_error=repr(ex), source="torch")
    if not out["cuda_available"]:
        out["guidance"] = ("PyTorch cannot use a GPU in this runtime. In Colab choose Runtime > Change runtime type > T4 GPU. Slow CPU analysis needs your confirmation.")
    return out


class Engine:
    """What the app uses: ``ensure()`` installs and loads the engine on first need, ``verify_gpu`` re-checks the GPU with PyTorch. Injectable for tests."""

    def __init__(self, installer: Callable[[str], None] | None = None, version_getter: Callable[[], str | None] = installed_version,
                 importer: Callable[[str], object] = importlib.import_module, torch_importer: Callable[[], object] | None = None):
        self._args = (installer, version_getter, importer)
        self._torch_importer = torch_importer

    def ensure(self) -> dict:
        return ensure_engine(*self._args)

    def verify_gpu(self, gpu: dict) -> dict:
        return verify_gpu(gpu, self._torch_importer)

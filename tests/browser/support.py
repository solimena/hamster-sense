"""Kernel-side and driver-side helpers for the real-browser tests (Voilà + Chrome). Synthetic data only."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def kernel_cell(root: Path, mode: str = "blob", clip: Path | None = None) -> str:
    """Code of the one notebook cell the server executes: builds the real App with a pixel-based stand-in model (no DeepLabCut).

    modes: "blob" (standard ipywidgets picker is primary), "native-ok" / "native-fail" / "native-cancel" (Colab-style native picker replaced by a fake).
    """
    patch = ""
    if mode == "dash-fail-once":  # the dashboard fails the first time it is drawn (after a successful analysis), then works
        patch = ("import hamstersense.dashboard.widgets as _W\n_orig = _W.build_dashboard\n_n = {'n': 0}\n"
                 "def _flaky(*a, **k):\n    _n['n'] += 1\n    if _n['n'] == 1:\n        raise RuntimeError('simulated dashboard rendering failure')\n    return _orig(*a, **k)\n"
                 "_W.build_dashboard = _flaky\n")
        mode = "blob"
    native = {"blob": "None", "native-ok": f"lambda: ('phone.mp4', open({str(clip)!r}, 'rb').read())", "native-fail": "_boom", "native-cancel": "lambda: None"}[mode]
    return (
        "import sys\n"
        f"sys.path[:0] = [{str(REPO / 'src')!r}, {str(REPO / 'tests')!r}]\n"
        "from test_app import _BlobAdapter\n"
        "from hamstersense import app as A\n"
        + patch +
        "def _boom():\n    raise RuntimeError('simulated: the Colab file chooser is not available')\n"
        f"APP = A.launch(root={str(root)!r}, repo_ref='test', commit='c'*40, expected_commit='c'*40, adapter_factory=lambda s, g: _BlobAdapter(),\n"
        f"               native_uploader={native}, use_native_upload={mode != 'blob'})\n"
    )


def write_notebook(path: Path, root: Path, mode: str = "blob", clip: Path | None = None) -> None:
    nb = {"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": kernel_cell(root, mode, clip)}],
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    path.write_text(json.dumps(nb))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Voila:
    def __init__(self, nb: Path, log: Path):
        self.port = free_port()
        self.proc = subprocess.Popen([sys.executable, "-m", "voila", str(nb), f"--port={self.port}", "--no-browser", "--Voila.ip=127.0.0.1",
                                      "--show_tracebacks=True"], stdout=open(log, "w"), stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        self.url = f"http://127.0.0.1:{self.port}/"
        for _ in range(150):  # wait for the "running at" line; a GET here would start (and waste) a kernel
            if "running at" in log.read_text(errors="ignore"):
                return
            if self.proc.poll() is not None:
                break
            time.sleep(0.2)
        self.stop()
        raise RuntimeError("voila did not start; see " + str(log))

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(10)
        except Exception:  # noqa: BLE001
            self.proc.kill()

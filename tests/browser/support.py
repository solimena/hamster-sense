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
    """Code of the one notebook cell the server executes: builds the real App with a synthetic stand-in model (no DeepLabCut).

    ``mode`` is "+"-joined tokens: blob (standard ipywidgets picker is primary) | native-ok | native-fail | native-cancel (a fake of Colab's native picker),
    slow (the stand-in model waits 6 s so the Processing screen can be looked at), it (the language detector answers 'it-IT'),
    fail-once (the representative frame and the report fail the first time they are drawn, after a successful analysis), dl (real browser downloads),
    nogpu (the runtime reports no GPU), drive-fail (Google refuses the Drive permission), shared-root (the same runtime folder across page loads: a kernel restart
    where /content survives). Every page load otherwise gets its own runtime folder and session history; the fake Drive folder is shared by all loads.
    """
    t = set(mode.split("+"))
    patch = ""
    if "fail-once" in t:
        patch = ("import hamstersense.dashboard.lite as _L\n_n = {'frame': 0, 'report': 0}\n_of, _or = _L.frame_card_html, _L.report_html\n"
                 "def _flaky_frame(*a, **k):\n    _n['frame'] += 1\n    if _n['frame'] == 1:\n        raise RuntimeError('simulated frame rendering failure')\n    return _of(*a, **k)\n"
                 "def _flaky_report(*a, **k):\n    _n['report'] += 1\n    if _n['report'] == 1:\n        raise RuntimeError('simulated report rendering failure')\n    return _or(*a, **k)\n"
                 "_L.frame_card_html, _L.report_html = _flaky_frame, _flaky_report\n")
    native = "None"
    for k, v in {"native-ok": f"lambda: ('phone.mp4', open({str(clip)!r}, 'rb').read())", "native-fail": "_boom", "native-cancel": "lambda: None"}.items():
        if k in t:
            native = v
    use_native = any(k.startswith("native") for k in t)
    delay = 6.0 if "slow" in t else 0.0
    lang = "language_detector=lambda: 'it-IT'," if "it" in t else ""
    gpu = "NOGPU" if "nogpu" in t else "GPU"
    mounter = "_refuse" if "drive-fail" in t else "(lambda mp: None)"
    return (
        "import sys, uuid, pathlib\n"
        f"sys.path[:0] = [{str(REPO / 'src')!r}, {str(REPO / 'tests')!r}, {str(REPO / 'tests' / 'browser')!r}]\n"
        "from stand_in import VisualAdapter\n"
        "from hamstersense import app as A\n"
        "from hamstersense.history import History\n"
        "GPU = {'cuda_available': True, 'gpu': 'Test GPU', 'torch_error': None, 'guidance': ''}\n"
        "NOGPU = {'cuda_available': False, 'gpu': None, 'torch_error': None, 'guidance': ''}\n"
        "def _refuse(mp):\n    raise RuntimeError('simulated: Google did not give permission')\n"
        f"_base = pathlib.Path({str(root)!r})\n"
        # every page load is a fresh runtime (own root and own session history); the fake Google Drive folder is shared, like the real one would be
        f"_root = _base if {'shared-root' in t!r} else _base / uuid.uuid4().hex[:8]\n"
        "(_base / 'gdrive' / 'MyDrive').mkdir(parents=True, exist_ok=True)\n"
        f"_hist = History(_root / 'history', {mounter}, drive_mount_point=str(_base / 'gdrive'))\n"
        + patch +
        "def _boom():\n    raise RuntimeError('simulated: the Colab file chooser is not available')\n"
        f"APP = A.launch(root=_root, repo_ref='test', commit='c'*40, expected_commit='c'*40, adapter_factory=lambda s, g: VisualAdapter({delay}),\n"
        f"               native_uploader={native}, use_native_upload={use_native}, {lang} gpu={gpu}, history=_hist, start={('home' if 'home' in t else 'upload')!r})\n"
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


# ------------------------------------------------------------------ shared browser helpers (tests and the screenshot script)
LOAD_MS = 90_000
RE_PICK = r"Choose a video|Scegli un video"


def constrain(page, outer_px: int | None) -> None:
    """Make the app's outer box ``outer_px`` wide, as inside Colab's narrower cells (the viewport stays as it is). None = unconstrained."""
    page.evaluate("(w) => { let s = document.getElementById('hs-test-width'); if (!s) { s = document.createElement('style'); s.id = 'hs-test-width'; document.head.appendChild(s); }"
                  " s.textContent = w ? '.hs-app{width:' + w + 'px !important;max-width:' + w + 'px !important;margin:0 auto !important}' : ''; }", outer_px)
    page.wait_for_timeout(200)


def open_page(browser, url, width, theme="light", height=900, mobile=None):
    mobile = (width < 700) if mobile is None else mobile
    ctx = browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=2 if mobile else 1, is_mobile=mobile, has_touch=mobile, color_scheme=theme)
    page = ctx.new_page()
    page.errors = []
    page.on("pageerror", lambda e: page.errors.append(str(e)))
    page.goto(url + ("?theme=dark" if theme == "dark" else ""))
    page.wait_for_selector(".hs-app .hs-brandname", timeout=LOAD_MS)
    page.wait_for_timeout(500)
    return ctx, page


def choose_answers(page, view_index=1):
    """Fill the three mandatory answers through the real controls (dropdown option 1 = fixed camera straight down)."""
    page.locator(".hs-app select").nth(0).select_option(index=view_index)
    page.locator(".hs-app select").nth(1).select_option(index=1)
    page.locator(".hs-app .widget-checkbox input[type=checkbox]").first.check()
    page.wait_for_timeout(300)


def pick_file(page, path, name=RE_PICK):
    import re

    with page.expect_file_chooser() as fc:
        page.get_by_role("button", name=re.compile(name)).first.click()
    fc.value.set_files(str(path))


def wait_results(page, timeout=120_000):
    page.wait_for_selector(".hs-app .hs-tiles", timeout=timeout)
    page.wait_for_timeout(600)


def open_all_sections(page):
    for b in page.locator(".hs-app button.hs-disc").all():
        if "hs-open" not in (b.get_attribute("class") or ""):
            b.click()
            page.wait_for_timeout(250)

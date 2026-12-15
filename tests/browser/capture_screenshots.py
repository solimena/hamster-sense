"""Capture the visual-acceptance screenshots of the three app states (Upload, Processing, Results) plus the report view, sections and errors.

Run:  python tests/browser/capture_screenshots.py OUTDIR
Real headless Chrome renders the real app through a local Voilà server (127.0.0.1 only, nothing is exposed or uploaded). The model is the synthetic
stand-in (tests/browser/stand_in.py) on a synthetic clip, so these images show the INTERFACE, not scientific output. This is neither Safari nor Colab.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import support  # noqa: E402
from phone import make_phone_clip  # noqa: E402
from playwright.sync_api import sync_playwright  # noqa: E402

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
# (label, viewport width, outer width of the app box or None)
SPECS = [("mobile-390", 390, None), ("narrow-240", 390, 240), ("desktop-1280", 1280, None)]


def journey(browser, server, label, vw, outer, out: Path, theme="light", it=False):
    tag = f"{label}-{theme}" + ("-it" if it else "")
    ctx, page = support.open_page(browser, server.url, vw, theme, height=3600 if vw < 700 else 2600)
    snap = lambda name: page.locator(".hs-app").screenshot(path=str(out / f"{tag}_{name}.png"))  # noqa: E731
    try:
        support.constrain(page, outer)
        snap("1-upload")
        support.choose_answers(page)
        snap("2-upload-ready")
        support.pick_file(page, server.clip, r"Choose a video|Scegli un video")
        page.wait_for_selector(".hs-processing", timeout=60_000)
        page.wait_for_timeout(1500)
        snap("3-processing")
        support.wait_results(page)
        snap("4-results")
        support.open_all_sections(page)
        snap("5-results-sections-open")
        page.get_by_role("button", name=__import__("re").compile("View report|Vedi il report")).click()
        page.wait_for_selector(".hs-app .hs-h1", timeout=10_000)
        page.wait_for_timeout(500)
        snap("6-report")
        assert not page.errors, page.errors
    finally:
        ctx.close()


def error_state(browser, server, label, vw, outer, out: Path):
    ctx, page = support.open_page(browser, server.url, vw, "light", height=3600 if vw < 700 else 2600)
    try:
        support.constrain(page, outer)
        support.choose_answers(page)
        bad = out / "notes.txt"
        bad.write_bytes(b"this is not a video" * 20)
        support.pick_file(page, bad)
        page.wait_for_selector(".hs-banner.bad", timeout=60_000)
        page.wait_for_timeout(400)
        page.locator(".hs-app").screenshot(path=str(out / f"{label}-light_7-error.png"))
        bad.unlink()
    finally:
        ctx.close()


def main(outdir: str) -> None:
    if not CHROME:
        sys.exit("no Chrome/Chromium found")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)
    clip = make_phone_clip(work / "phone.mp4", n=60)
    servers = {}
    try:
        for mode in ("blob+slow", "blob+slow+it", "blob"):
            nb = work / f"{mode}.ipynb"
            support.write_notebook(nb, work / f"root-{mode}", mode, clip)
            servers[mode] = support.Voila(nb, work / f"{mode}.log")
            servers[mode].clip = clip
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
            for label, vw, outer in SPECS:
                journey(browser, servers["blob+slow"], label, vw, outer, out)
                error_state(browser, servers["blob"], label, vw, outer, out)
            journey(browser, servers["blob+slow"], "mobile-390", 390, None, out, theme="dark")  # dark Colab/Jupyter host theme
            journey(browser, servers["blob+slow+it"], "mobile-390", 390, None, out, it=True)  # Italian
            browser.close()
    finally:
        for s in servers.values():
            s.stop()
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {len(list(out.glob('*.png')))} screenshots to {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "screenshots")

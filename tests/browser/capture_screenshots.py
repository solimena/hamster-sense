"""Capture the visual-acceptance screenshots of the three app states (Upload, Processing, Results) plus the report view, sections and errors;
with the argument ``history`` the round-8 screens (saved analyses, duplicate and CPU confirmation, Drive recovery).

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


def _btn(page, pattern):
    import re

    return page.get_by_role("button", name=re.compile(pattern)).first


def history_journey(browser, servers, label, vw, outer, out: Path, theme="light", it=False):
    """Round 8: the history card, duplicate and CPU confirmations, the saved-analyses list, delete confirmation and recovery through a (fake) Drive."""
    tag = f"history-{label}-{theme}" + ("-it" if it else "")
    sfx = "+it" if it else ""
    pick = r"Choose a video|Scegli un video"
    h = 3600 if vw < 700 else 2600

    def page_for(mode):
        ctx, pg = support.open_page(browser, servers[mode + sfx].url, vw, theme, height=h)
        support.constrain(pg, outer)
        return ctx, pg

    def snap(pg, name):
        pg.wait_for_timeout(300)
        pg.locator(".hs-app").screenshot(path=str(out / f"{tag}_{name}.png"))

    ctx, page = page_for("blob+hist")
    try:
        snap(page, "1-start-empty")
        _btn(page, "How is my history stored|Come viene salvata").click()
        snap(page, "2-start-drive-explained")
        support.choose_answers(page)
        support.pick_file(page, servers["clip"], pick)
        support.wait_results(page)
        snap(page, "3-results-saved")
        _btn(page, "New analysis|Nuova analisi").click()
        page.wait_for_selector(".hs-app .hs-drop")
        snap(page, "4-start-with-saved")
        support.choose_answers(page)
        support.pick_file(page, servers["clip"], pick)
        page.wait_for_selector("text=/already analysed|Hai già analizzato/")
        snap(page, "5-confirm-duplicate")
        _btn(page, "Open the saved result|Apri il risultato salvato").click()
        page.wait_for_selector(".hs-app .hs-tiles")
        page.wait_for_timeout(600)
        snap(page, "6-results-from-history")
        _btn(page, "Saved analyses|Analisi salvate").click()
        page.wait_for_selector("text=/Saved analyses \\(|Analisi salvate \\(/")
        snap(page, "7-history-list")
        page.locator(".hs-app button", has_text=__import__("re").compile("^(Delete|Elimina)$")).first.click()
        page.wait_for_selector("text=/permanently|definitivo/")
        snap(page, "8-delete-confirm")
        assert not page.errors, page.errors
    finally:
        ctx.close()
    ctx, page = page_for("blob+store")
    try:
        _btn(page, "What is kept|Cosa viene conservato").click()
        snap(page, "11-what-is-kept")
        _btn(page, "Keep full archives instead|Conserva archivi completi").click()
        support.choose_answers(page)
        support.pick_file(page, servers["clip"], pick)
        page.wait_for_selector("text=/Save the full archive|Salvare l.archivio completo/")
        snap(page, "12-full-archive-question")
        _btn(page, "Save compact archive|Salva archivio compatto").click()
        support.wait_results(page)
        snap(page, "13-results-compact-saved")
        _btn(page, "Saved analyses|Analisi salvate").click()
        page.wait_for_selector("text=/Saved analyses \\(|Analisi salvate \\(/")
        _btn(page, "Clean up storage|Pulisci lo spazio").click()
        _btn(page, "Delete all saved|Elimina tutte").click()
        snap(page, "14-cleanup-confirm")
        assert not page.errors, page.errors
    finally:
        ctx.close()
    ctx, page = page_for("blob+nogpu+cpu")
    try:
        snap(page, "9-start-no-gpu")
        support.choose_answers(page)
        support.pick_file(page, servers["clip"], pick)
        page.wait_for_selector("text=/No GPU: this will be slow|Nessuna GPU: sarà lento/")
        snap(page, "10-confirm-cpu")
        assert not page.errors, page.errors
    finally:
        ctx.close()
    ctx, page = page_for("blob+drv")
    try:
        _btn(page, "Save history to my Google Drive|Salva la cronologia sul mio Google Drive").click()
        page.wait_for_selector("text=/Google Drive connected|Google Drive collegato/")
        support.choose_answers(page)
        support.pick_file(page, servers["clip"], pick)
        support.wait_results(page)
    finally:
        ctx.close()
    ctx, page = page_for("blob+drv")  # a new page load = a new runtime; only the fake Drive remains
    try:
        snap(page, "11-start-new-runtime")
        _btn(page, "Save history to my Google Drive|Salva la cronologia sul mio Google Drive").click()
        page.wait_for_selector("text=phone.mp4")
        snap(page, "12-drive-restored")
        assert not page.errors, page.errors
    finally:
        ctx.close()


def main_history(outdir: str) -> None:
    if not CHROME:
        sys.exit("no Chrome/Chromium found")
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    work = out / "_work"
    work.mkdir(exist_ok=True)
    clip = make_phone_clip(work / "phone.mp4", n=60)
    servers: dict = {"clip": clip}
    try:
        for suffix in ("", "+it"):
            for base in ("blob+hist", "blob+nogpu+cpu", "blob+drv", "blob+store"):
                mode = base + suffix
                nb = work / f"{mode}.ipynb"
                support.write_notebook(nb, work / f"root-{mode}", mode, clip)
                servers[mode] = support.Voila(nb, work / f"{mode}.log")
        with sync_playwright() as p:
            browser = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
            for label, vw, outer in SPECS:
                history_journey(browser, servers, label, vw, outer, out)
            history_journey(browser, servers, "mobile-390", 390, None, out, theme="dark")
            history_journey(browser, servers, "mobile-390", 390, None, out, it=True)
            browser.close()
    finally:
        for k, v in servers.items():
            if k != "clip":
                v.stop()
        shutil.rmtree(work, ignore_errors=True)
    print(f"wrote {len(list(out.glob('history-*.png')))} history screenshots to {out}")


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
    # python capture_screenshots.py OUTDIR            -> the Upload/Processing/Results/report/error set (round 7)
    # python capture_screenshots.py OUTDIR history    -> history, duplicate/CPU confirmation, Drive recovery (round 8)
    (main_history if sys.argv[2:3] == ["history"] else main)(sys.argv[1] if len(sys.argv) > 1 else "screenshots")

"""Real-browser tests of round 8: private history, reopening without inference, duplicate detection, Drive opt-in/recovery, CPU confirmation.

Same setup as test_app_browser.py (Voilà serves the real App from a real kernel; headless Chrome renders it). Every page load is a fresh runtime with its own
session history; the *fake* Google Drive is a folder shared by all page loads of one server, so "the runtime was recycled, Drive remains" is a new page load.

NOT covered: the real Google Drive mount and its permission window, iOS Safari, Colab's widget manager, a real DeepLabCut model. Synthetic data only.
"""

import re

from playwright.sync_api import expect
import zipfile

import pytest
from support import choose_answers, constrain, open_page, pick_file, wait_results
from test_app_browser import (  # noqa: F401 - shared fixtures and helpers
    JS_CONTRAST,
    browser,
    clip,
    inner,
    open_app,
    pytestmark,
    servers,
)
from test_app_browser import assert_fits as _assert_fits

THEMES = ("light", "dark")


def assert_fits(page, what=""):
    _assert_fits(page, what)
    assert not page.errors, page.errors


def btn(page, name):
    return page.get_by_role("button", name=re.compile(name)).first


def watch_processing(page):
    """Remember whether the Processing screen was ever shown (an analysis was started) from now on."""
    page.evaluate("window.__sawProcessing = false; new MutationObserver(() => { if (document.querySelector('.hs-app .hs-processing')) window.__sawProcessing = true; })"
                  ".observe(document.body, {subtree: true, childList: true});")


def saw_processing(page) -> bool:
    return page.evaluate("window.__sawProcessing")


def analyse(page, clip):
    choose_answers(page)
    pick_file(page, clip)
    wait_results(page)


def new_analysis(page):
    btn(page, "New analysis").click()
    page.wait_for_selector(".hs-app .hs-drop")


# ------------------------------------------------------------------ start screen
@pytest.mark.parametrize("container", (240, 390))
def test_the_start_screen_shows_where_results_are_kept_and_drive_is_opt_in(browser, servers, container):
    ctx, page = open_app(browser, servers, 390, container=container, mode="blob+first")
    try:
        t = inner(page)
        assert "Your analyses" in t and "No saved analyses yet" in t and "Colab disconnects" in t
        assert btn(page, "Save history to my Google Drive").is_visible() and btn(page, "How is my history stored").is_visible()
        assert btn(page, "Save history to my Google Drive").bounding_box()["height"] >= 44
        assert "Google will ask you" not in t  # the explanation is one tap away, not in the way
        btn(page, "How is my history stored").click()
        page.wait_for_timeout(300)
        t2 = inner(page)
        assert "Google will ask you to allow access" in t2 and "never your video" in t2 and "technically see your Drive" in t2
        assert "Google Drive connected" not in t2  # nothing was connected by looking at the explanation
        assert_fits(page, "start screen with the Drive explanation")
    finally:
        ctx.close()


def test_a_drive_refusal_is_explained_and_the_app_keeps_working(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+drive-fail")
    try:
        btn(page, "Save history to my Google Drive").click()
        page.wait_for_selector("text=could not be connected")
        t = inner(page)
        assert "Google did not give permission" in t and "stays here until Colab disconnects" in t
        analyse(page, clip)
        assert "lasts only until Colab disconnects" in inner(page) and not page.errors
    finally:
        ctx.close()


# ------------------------------------------------------------------ saved, reopened, duplicates
@pytest.mark.parametrize("container", (240, 390))
def test_a_finished_analysis_is_saved_and_reopens_without_running_again(browser, servers, clip, container):
    ctx, page = open_app(browser, servers, 390, container=container, mode="blob+reopen")
    try:
        analyse(page, clip)
        assert "Saved to your history" in inner(page) and btn(page, "Saved analyses").is_visible()
        new_analysis(page)
        t = inner(page)
        assert "phone.mp4" in t and "Until Colab disconnects" in t and btn(page, "^Open$").is_visible()  # the latest analysis is right on the start screen
        assert_fits(page, "start screen with a saved analysis")
        watch_processing(page)
        btn(page, "^Open$").click()
        page.wait_for_selector(".hs-app .hs-tiles")
        page.wait_for_timeout(500)
        t = inner(page)
        assert "Nothing was analysed again" in t and "never stored in the history" in t and page.locator(".hs-tile").count() == 4
        assert not saw_processing(page)  # no inference started
        img = page.locator(".hs-app .hs-media img").first
        assert img.evaluate("i => i.complete && i.naturalWidth > 0")
        assert page.locator(".hs-app video").count() == 0  # a compact archive keeps no video, and the page says so instead of showing a broken player
        assert "not kept in a compact archive" in t and "Compact archive" in t and "Not available: your video" in t
        assert_fits(page, "results of a compact archive")
        btn(page, "View report").click()
        page.wait_for_selector(".hs-kv")
        assert "Report" in inner(page)
        assert_fits(page, "report of a saved analysis")
    finally:
        ctx.close()


def test_the_same_video_again_offers_the_saved_result_and_analyse_again_still_works(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+dup")
    try:
        analyse(page, clip)
        new_analysis(page)
        choose_answers(page)
        watch_processing(page)
        pick_file(page, clip)
        page.wait_for_selector("text=You already analysed this video")
        t = inner(page)
        assert "same video, model, settings and software" in t and "phone.mp4" in t
        assert btn(page, "Open the saved result").is_visible() and btn(page, "Analyse again anyway").is_visible() and btn(page, "Cancel").is_visible()
        assert page.locator(".hs-app .hs-drop").count() == 0 and not saw_processing(page)  # one screen: nothing is running, the upload area is gone
        for b in ("Open the saved result", "Analyse again anyway", "Cancel"):
            assert btn(page, b).bounding_box()["height"] >= 44
        assert_fits(page, "duplicate screen")
        btn(page, "Analyse again anyway").click()
        wait_results(page)
        assert saw_processing(page)
        t = inner(page)
        assert "Nothing was analysed again" not in t
        btn(page, "Saved analyses").click()
        page.wait_for_selector("text=Saved analyses (2)")
    finally:
        ctx.close()


# ------------------------------------------------------------------ CPU confirmation
def test_without_a_gpu_the_app_asks_before_starting_and_cancel_starts_nothing(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+nogpu")
    try:
        assert "No GPU: CPU only, slow (asks first)" in inner(page)
        choose_answers(page)
        watch_processing(page)
        pick_file(page, clip)
        page.wait_for_selector("text=No GPU: this will be slow")
        t = inner(page)
        assert "many times longer" in t and "no time estimate" in t and "restarts the session" in t and "erase" in t
        assert btn(page, "Continue on CPU").is_visible() and btn(page, "Cancel").is_visible()
        assert not saw_processing(page) and page.locator(".hs-app .hs-drop").count() == 0
        assert_fits(page, "CPU confirmation")
        btn(page, "Cancel").click()
        page.wait_for_selector("text=Nothing was analysed")
        assert not saw_processing(page) and page.locator(".hs-app .hs-drop").count() == 1
        pick_file(page, clip)
        page.wait_for_selector("text=No GPU: this will be slow")
        btn(page, "Continue on CPU").click()
        wait_results(page)
        assert saw_processing(page)
    finally:
        ctx.close()


# ------------------------------------------------------------------ history screen
@pytest.mark.parametrize("container", (240, 390))
def test_history_screen_lists_exports_and_deletes_with_a_confirmation(browser, servers, clip, tmp_path, container):
    ctx, page = open_app(browser, servers, 390, container=container, mode="blob+list")
    try:
        analyse(page, clip)
        new_analysis(page)
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector("text=You already analysed this video")
        btn(page, "Analyse again anyway").click()
        wait_results(page)
        btn(page, "Saved analyses").click()
        page.wait_for_selector("text=Saved analyses (2)")
        expect(page.locator(".hs-app button", has_text=re.compile("^Open$"))).to_have_count(2, timeout=30_000)  # rows are drawn after the heading
        assert_fits(page, "history screen")
        with page.expect_download(timeout=60_000) as dl:
            page.locator(".hs-app button", has_text=re.compile("^ZIP$")).first.click()
        z = tmp_path / "entry.zip"
        dl.value.save_as(str(z))
        assert zipfile.ZipFile(z).testzip() is None and "MANIFEST.json" in zipfile.ZipFile(z).namelist()
        page.wait_for_selector("text=Download started")
        page.locator(".hs-app button", has_text=re.compile("^Delete$")).first.click()
        page.wait_for_selector("text=permanently")
        assert btn(page, "Yes, delete").is_visible() and btn(page, "Keep it").is_visible()
        assert_fits(page, "delete confirmation")
        btn(page, "Keep it").click()
        page.wait_for_timeout(300)
        expect(page.locator(".hs-app button", has_text=re.compile("^Open$"))).to_have_count(2, timeout=30_000)  # nothing was deleted
        page.locator(".hs-app button", has_text=re.compile("^Delete$")).first.click()
        btn(page, "Yes, delete").click()
        page.wait_for_selector("text=Deleted from your history")
        expect(page.locator(".hs-app button", has_text=re.compile("^Open$"))).to_have_count(1, timeout=30_000)
        assert "Saved analyses (1)" in inner(page)
        page.locator(".hs-app button", has_text=re.compile("^Open$")).first.click()
        page.wait_for_selector(".hs-app .hs-tiles")
        assert "Nothing was analysed again" in inner(page)
    finally:
        ctx.close()


# ------------------------------------------------------------------ recovery after a disconnection (fake Drive shared across runtimes)
def test_results_return_from_drive_after_the_runtime_is_recycled(browser, servers, clip):
    mode = "blob+recovery"
    ctx, page = open_app(browser, servers, 390, mode=mode)
    try:
        btn(page, "Save history to my Google Drive").click()
        page.wait_for_selector("text=Google Drive connected")
        assert "saved in your own Google Drive" in inner(page) and not btn(page, "Save history to my Google Drive").is_visible()
        analyse(page, clip)
        assert "Saved to your history in Google Drive" in inner(page)
    finally:
        ctx.close()
    # a new page load = a new Colab runtime: nothing local, only the fake Drive remains
    ctx, page = open_app(browser, servers, 390, mode=mode)
    try:
        assert "No saved analyses yet" in inner(page)  # nothing is read from Drive until the person connects it
        btn(page, "Save history to my Google Drive").click()
        page.wait_for_selector("text=phone.mp4")
        t = inner(page)
        assert "In Google Drive" in t and "saved in your own Google Drive" in t
        watch_processing(page)
        btn(page, "^Open$").click()
        page.wait_for_selector(".hs-app .hs-tiles")
        assert not saw_processing(page) and "Nothing was analysed again" in inner(page)
        # and analysing the same video in the new runtime is recognised, because the duplicate check reads Drive too
        new_analysis(page)
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector("text=You already analysed this video")
    finally:
        ctx.close()


# ------------------------------------------------------------------ language and themes
def test_history_and_confirmation_screens_are_available_in_italian(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+it+nogpu+itl")
    try:
        t = inner(page)
        assert "Le tue analisi" in t and "Salva la cronologia sul mio Google Drive" in t and "Nessuna GPU" in t
        choose_answers(page)
        pick_file(page, clip, name=r"Scegli un video")
        page.wait_for_selector("text=Nessuna GPU: sarà lento")
        assert "Continua con la CPU" in inner(page) and "Annulla" in inner(page)
        btn(page, "Continua con la CPU").click()
        wait_results(page)
        btn(page, "Analisi salvate").click()
        page.wait_for_selector("text=Analisi salvate (1)")
        expect(btn(page, "^Apri$")).to_be_visible()  # wait for the list to be drawn (a slower runner drew it after the heading in CI)
        expect(btn(page, "^Elimina$")).to_be_visible()
        assert_fits(page, "history screen (it)")
    finally:
        ctx.close()


@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("container", (240, 390))
def test_new_screens_are_readable_and_fit_in_both_host_themes(browser, servers, clip, theme, container):
    ctx, page = open_page(browser, servers("blob+nogpu+themes").url, 390, theme)
    try:
        constrain(page, container)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # start screen with the history card and the warning chips
        btn(page, "How is my history stored").click()
        page.wait_for_timeout(300)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector("text=No GPU: this will be slow")
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # confirmation screen
        assert_fits(page, "confirm")
        btn(page, "Continue on CPU").click()
        wait_results(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # results with the device chip and the history banner
        btn(page, "Saved analyses").click()
        page.wait_for_selector("text=Saved analyses (1)")
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # history screen
        page.locator(".hs-app button", has_text=re.compile("^Delete$")).first.click()
        page.wait_for_selector("text=permanently")
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # delete confirmation
        assert_fits(page, "history screen")
    finally:
        ctx.close()


# ------------------------------------------------------------------ storage efficiency and data minimisation
def test_compact_is_the_default_and_the_full_archive_asks_with_an_exact_size(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob")
    try:
        t = inner(page)
        assert "Compact archive" in t and "HamsterSense uses" in t
        btn(page, "What is kept").click()
        page.wait_for_selector("text=Not kept: your video")
        assert "Your original video is still never stored" in inner(page)
        assert_fits(page, "what is kept")
        btn(page, "Keep full archives instead").click()
        page.wait_for_selector("text=Now saving: Full archive")
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector("text=Save the full archive?")
        t = inner(page)
        assert "As a full archive this analysis would use" in t and "compact archive would use" in t
        assert btn(page, "Save full archive \\(").is_visible() and btn(page, "Save compact archive \\(").is_visible()
        assert page.get_by_role("button", name=re.compile("Cancel|Back")).count() == 0 or not page.get_by_role("button", name=re.compile("^Cancel$")).is_visible()
        assert_fits(page, "full archive question")
        btn(page, "Save full archive \\(").click()
        wait_results(page)
        assert "Full archive" in inner(page) and page.locator(".hs-app video").count() >= 1  # the full archive kept the annotated video
    finally:
        ctx.close()


def test_bulk_cleanup_asks_first_and_frees_space(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+list")
    try:
        analyse(page, clip)
        new_analysis(page)
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector("text=You already analysed this video")
        btn(page, "Analyse again anyway").click()
        wait_results(page)
        btn(page, "Saved analyses").click()
        page.wait_for_selector("text=Saved analyses (2)")
        assert "HamsterSense uses" in inner(page)
        btn(page, "Clean up storage").click()
        btn(page, "Delete all saved analyses \\(2\\)").click()
        page.wait_for_selector("text=Permanently delete all 2")
        assert_fits(page, "cleanup confirmation")
        btn(page, "Keep it").click()
        expect(page.locator(".hs-app button", has_text=re.compile("^Open$"))).to_have_count(2, timeout=30_000)
        btn(page, "Delete all saved analyses \\(2\\)").click()
        btn(page, "Yes, delete").click()
        page.wait_for_selector("text=Deleted 2")
        assert "freed" in inner(page) and "No saved analyses yet" in inner(page)
    finally:
        ctx.close()

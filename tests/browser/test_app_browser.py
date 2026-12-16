"""Real-browser tests of the consumer app: a Voilà server runs the real kernel code, headless Chrome (phone-sized, touch, light + dark host themes) renders it.

Covers: the three mutually exclusive screens; layout at outer app widths 240/280/320/390 px and a desktop viewport (no horizontal scroll, no nested
scrolling containers, no truncated buttons or dropdown labels, >= 44 px targets); readable explicit colours in every state and both host themes; real
interaction (gating, file chooser, processing content, results, in-app report, real browser downloads, lazy detail sections, errors and recovery,
language switch, native-uploader fallbacks, failure of drawing after a successful analysis).

NOT covered: iOS Safari (WebKit is not available here; Chrome device emulation is not Safari), Colab's own widget manager / iframe / ``files.download``,
real touch keyboards, large uploads, a real DeepLabCut model. Synthetic data only; skipped (reported, not hidden) when Chrome/Voila/Playwright are missing.
"""

import os
import re
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("voila")
pytest.importorskip("ipykernel")
import support  # noqa: E402
from support import choose_answers, constrain, open_all_sections, open_page, pick_file, wait_results  # noqa: E402

sys.path.insert(0, str(support.REPO / "tests"))
from phone import have_ffmpeg, make_phone_clip  # noqa: E402

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
REQUIRED = os.environ.get("HAMSTERSENSE_REQUIRE_BROWSER") == "1"  # set in CI: missing prerequisites fail instead of skipping
pytestmark = [pytest.mark.skipif(CHROME is None and not REQUIRED, reason="no Chrome/Chromium: browser tests NOT RUN"),
              pytest.mark.skipif(not have_ffmpeg() and not REQUIRED, reason="ffmpeg missing: browser tests NOT RUN")]


def test_prerequisites_present_when_required():
    if REQUIRED:
        assert CHROME and have_ffmpeg(), "HAMSTERSENSE_REQUIRE_BROWSER=1 but Chrome or ffmpeg is missing"


THEMES = ("light", "dark")
CONTAINERS = (240, 280, 320, 390, None)  # outer width of the app box in px; None = as wide as the phone viewport
PICK = re.compile(support.RE_PICK)


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_phone_clip(tmp_path_factory.mktemp("bclip") / "phone.mp4", n=60)


@pytest.fixture(scope="module")
def servers(tmp_path_factory, clip):
    made, d = {}, tmp_path_factory.mktemp("voila")

    def get(mode):
        if mode not in made:
            nb = d / f"{mode.replace('+', '_')}.ipynb"
            support.write_notebook(nb, d / f"root-{mode.replace('+', '_')}", mode, clip)
            made[mode] = support.Voila(nb, d / f"{mode.replace('+', '_')}.log")
        return made[mode]

    yield get
    for v in made.values():
        v.stop()


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as p:
        b = p.chromium.launch(executable_path=CHROME, headless=True, args=["--no-sandbox"])
        yield b
        b.close()


def open_app(browser, servers, width=390, theme="light", mode="blob", container=None):
    ctx, page = open_page(browser, servers(mode).url, width, theme)
    constrain(page, container)
    return ctx, page


# in-page helpers -----------------------------------------------------------------------------------------------------------------------------
JS_CONTRAST = """
(minNormal, minDisabled) => {
  const num = c => c.match(/[\\d.]+/g).map(Number);
  const lin = v => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
  const lum = ([r, g, b]) => 0.2126 * lin(r) + 0.7152 * lin(g) + 0.0722 * lin(b);
  const bgOf = el => { while (el) { const c = getComputedStyle(el).backgroundColor; const n = num(c);
      if (n.length >= 3 && !(n.length === 4 && n[3] === 0) && c !== 'transparent') return n.slice(0, 3); el = el.parentElement; } return [255, 255, 255]; };
  const bad = [];
  for (const el of document.querySelectorAll('.hs-app *')) {
    if (el.closest('svg, .js-plotly-plot, video, .plotly')) continue;
    const own = [...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim());
    const isCtl = el.matches('select, input:not([type=checkbox]):not([type=file]), textarea');
    if (!own && !isCtl) continue;
    const r = el.getBoundingClientRect(); if (r.width === 0 || r.height === 0) continue;
    const cs = getComputedStyle(el); if (cs.visibility === 'hidden' || cs.display === 'none') continue;
    const fg = num(cs.color), op = parseFloat(cs.opacity);
    const a = lum(fg), b = lum(bgOf(el)); const ratio = (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
    const disabled = el.disabled || el.closest('button:disabled');
    const need = disabled ? minDisabled : minNormal;
    if (ratio < need || op < 1) bad.push(`${el.tagName}.${el.className} "${(el.textContent || '').trim().slice(0, 40)}" ratio=${ratio.toFixed(2)} need=${need} opacity=${op}`);
  }
  return bad;
}
"""

JS_LAYOUT = """
() => {
  const app = document.querySelector('.hs-app'); const ar = app.getBoundingClientRect();
  const out = {hscroll: [], outside: [], truncated: [], small: [], nested: [], selects: []};
  if (app.scrollWidth > app.clientWidth + 1) out.hscroll.push(`app ${app.scrollWidth} > ${app.clientWidth}`);
  if (document.documentElement.scrollWidth > innerWidth + 1) out.hscroll.push(`page ${document.documentElement.scrollWidth} > ${innerWidth}`);
  const visible = el => { const r = el.getBoundingClientRect(); const cs = getComputedStyle(el); return r.width > 0 && r.height > 0 && cs.visibility !== 'hidden' && cs.display !== 'none'; };
  const cv = document.createElement('canvas').getContext('2d');
  for (const el of app.querySelectorAll('*')) {
    if (!visible(el) || el.closest('svg') && el.tagName !== 'svg') continue;
    const r = el.getBoundingClientRect(), cs = getComputedStyle(el);
    if (cs.position === 'absolute' && el.classList.contains('hs-sr')) continue;
    if (r.right > ar.right + 0.5 || r.left < ar.left - 0.5) out.outside.push(`${el.tagName}.${el.className} [${r.left.toFixed(0)}..${r.right.toFixed(0)}] app [${ar.left.toFixed(0)}..${ar.right.toFixed(0)}]`);
    if (/(auto|scroll)/.test(cs.overflowX + ' ' + cs.overflowY) && (el.scrollHeight > el.clientHeight + 1 || el.scrollWidth > el.clientWidth + 1))
      out.nested.push(`${el.tagName}.${el.className} ${el.scrollWidth}x${el.scrollHeight} in ${el.clientWidth}x${el.clientHeight}`);
    if (el.matches('button')) {
      if (el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1) out.truncated.push(`${el.textContent.trim() || el.title} (${el.scrollWidth}x${el.scrollHeight} in ${el.clientWidth}x${el.clientHeight})`);
      if (cs.textOverflow === 'ellipsis') out.truncated.push('ellipsis: ' + el.textContent.trim());
    }
    if (el.matches('button, select, input[type=text], .widget-checkbox label:not(.widget-label)') && r.height < 43.5) out.small.push(`${el.tagName} "${(el.textContent || el.title || '').trim().slice(0, 30)}" h=${r.height.toFixed(0)}`);
    if (el.matches('select, input[type=text]') && parseFloat(cs.fontSize) < 16) out.small.push(`${el.tagName} font<16px (iOS would zoom)`);
    if (el.matches('select')) {  // a native dropdown cannot wrap: every option must fit
      cv.font = cs.font; const room = el.clientWidth - parseFloat(cs.paddingLeft) - parseFloat(cs.paddingRight);
      for (const o of el.options) { const w = cv.measureText(o.text).width; if (w > room) out.selects.push(`"${o.text}" ${w.toFixed(0)}px > ${room.toFixed(0)}px`); }
    }
  }
  return out;
}
"""


def assert_fits(page, what=""):
    lay = page.evaluate(JS_LAYOUT)
    assert not any(lay.values()), (what, lay)


def visible_screen(page):
    """Which of the three screens is on the page (by its own markers). Exactly one must be."""
    on = []
    if page.locator(".hs-app .hs-drop").count():
        on.append("upload")
    if page.locator(".hs-app .hs-processing").count():
        on.append("processing")
    if page.locator(".hs-app .hs-tiles").count() or page.locator(".hs-app .hs-h1", has_text=re.compile("^(Report|Risultati)$")).count():
        on.append("results")
    return on


def inner(page):
    return page.locator(".hs-app").inner_text()


def journey_to_results(page, clip):
    choose_answers(page)
    pick_file(page, clip)
    wait_results(page)


# ------------------------------------------------------------------ layout: the Upload screen at every width
@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("container", CONTAINERS)
def test_upload_screen_fits_every_container_width(browser, servers, container, theme):
    ctx, page = open_app(browser, servers, 390, theme, container=container)
    try:
        assert visible_screen(page) == ["upload"]
        assert_fits(page, "initial")
        choose_answers(page)
        assert_fits(page, "answers chosen")
        open_all_sections(page)  # "Other ways to add a video" and Advanced settings must fit too
        assert_fits(page, "sections open")
        assert page.locator(".hs-app .jupyter-button.hs-primary").first.is_visible()
        assert not page.errors, page.errors
    finally:
        ctx.close()


def test_upload_screen_fits_a_desktop_viewport(browser, servers):
    ctx, page = open_page(browser, servers("blob").url, 1280, "light", height=900)
    try:
        assert_fits(page)
        box = page.locator(".hs-app").bounding_box()
        assert box["width"] <= 780 and box["x"] > 100  # a centred, bounded column, not a stretched form
    finally:
        ctx.close()


# ------------------------------------------------------------------ colours: every state of every screen, both host themes
@pytest.mark.parametrize("theme", THEMES)
def test_every_text_and_control_has_readable_explicit_colours_on_all_screens(browser, servers, clip, theme):
    ctx, page = open_app(browser, servers, 375, theme, mode="blob+slow")
    try:
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # initial state incl. disabled controls
        page.locator(".hs-app select").nth(0).select_option(index=1)
        page.wait_for_timeout(200)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        choose_answers(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # enabled primary button, filled dropdowns, ready banner
        page.get_by_role("button", name=PICK).first.focus()
        outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle + '|' + getComputedStyle(document.activeElement).outlineWidth")
        assert outline.startswith("solid") and not outline.endswith("|0px"), outline  # visible focus ring
        open_all_sections(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        pick_file(page, clip)
        page.wait_for_selector(".hs-processing", timeout=60_000)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # Processing screen
        wait_results(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # Results screen
        open_all_sections(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # every detail section
        page.get_by_role("button", name=re.compile("View report")).click()
        page.wait_for_selector(".hs-kv")
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # in-app report
        for sel in (".hs-app", ".hs-card", ".hs-secondary"):
            bg = page.evaluate("(s) => getComputedStyle(document.querySelector(s)).backgroundColor", sel)
            assert bg not in ("rgb(251, 247, 236)", "rgb(255, 253, 247)"), (sel, bg)  # no ivory/beige
    finally:
        ctx.close()


def test_design_tokens_are_what_is_painted(browser, servers):
    ctx, page = open_app(browser, servers, 390)
    try:
        css = lambda sel, prop: page.evaluate("([s, p]) => getComputedStyle(document.querySelector(s))[p]", [sel, prop])  # noqa: E731
        assert css(".hs-app", "backgroundColor") == "rgb(247, 248, 245)"  # #F7F8F5
        assert css(".hs-app .hs-card", "backgroundColor") == "rgb(255, 255, 255)"  # cards #FFFFFF
        assert css(".hs-app .hs-logo", "backgroundColor") == "rgb(66, 107, 80)"  # primary #426B50
        assert css(".hs-app .hs-h1", "color") == "rgb(37, 51, 43)"  # text #25332B
        assert float(css(".hs-app .hs-card", "borderTopLeftRadius")[:-2]) >= 16  # rounded cards
        choose_answers(page)
        assert css(".hs-app .jupyter-button.hs-primary", "backgroundColor") == "rgb(66, 107, 80)"
        assert "Inter" in css(".hs-app", "fontFamily") and "system-ui" in css(".hs-app", "fontFamily")
    finally:
        ctx.close()


# ------------------------------------------------------------------ interaction + exclusive screens
def test_upload_is_locked_then_unlocked_by_the_three_answers(browser, servers):
    ctx, page = open_app(browser, servers, 390)
    try:
        btn = page.get_by_role("button", name=PICK).first
        assert btn.is_disabled() and "To continue" in inner(page)
        page.locator(".hs-app select").nth(0).select_option(index=1)
        assert btn.is_disabled()
        page.locator(".hs-app select").nth(1).select_option(index=1)
        assert btn.is_disabled()
        page.locator(".hs-app .widget-checkbox input[type=checkbox]").first.check()
        page.wait_for_timeout(300)
        assert not btn.is_disabled() and "Ready" in inner(page)
        page.locator(".hs-app .widget-checkbox input[type=checkbox]").first.uncheck()
        page.wait_for_timeout(300)
        assert btn.is_disabled()  # withdrawing consent locks it again
    finally:
        ctx.close()


@pytest.mark.parametrize("theme", THEMES)
def test_exactly_one_screen_is_shown_and_each_replaces_the_previous(browser, servers, clip, theme):
    ctx, page = open_app(browser, servers, 390, theme, mode="blob+slow")
    try:
        assert visible_screen(page) == ["upload"]
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector(".hs-processing", timeout=60_000)
        assert visible_screen(page) == ["processing"]
        assert page.locator(".hs-app select:visible").count() == 0 and page.locator(".hs-app .hs-drop").count() == 0  # the Upload screen is gone, not scrolled past
        wait_results(page)
        assert visible_screen(page) == ["results"] and page.locator(".hs-processing").count() == 0 and page.locator(".hs-app select:visible").count() == 0
        page.get_by_role("button", name=re.compile("View report")).click()
        page.wait_for_selector(".hs-kv")
        assert visible_screen(page) == ["results"] and page.locator(".hs-tiles").count() == 0  # the report replaces the summary
        page.get_by_role("button", name=re.compile("Back to results")).first.click()
        page.wait_for_selector(".hs-tiles")
        page.get_by_role("button", name=re.compile("New analysis")).click()
        page.wait_for_selector(".hs-drop")
        assert visible_screen(page) == ["upload"]
    finally:
        ctx.close()


@pytest.mark.parametrize("container", (240, 390))
def test_processing_screen_shows_filename_real_stages_and_no_invented_numbers(browser, servers, clip, container):
    ctx, page = open_app(browser, servers, 390, mode="blob+slow", container=container)
    try:
        choose_answers(page)
        pick_file(page, clip)
        page.wait_for_selector(".hs-processing", timeout=60_000)
        page.wait_for_timeout(1500)
        text = inner(page)
        assert "phone.mp4" in text and "Analysing your video" in text
        assert page.locator(".hs-stages li").count() == 5 and re.search(r"Step \d of 5", text)
        for stage in ("Preparing your video", "Checking every frame", "Finding landmarks", "Saving results and drawing the video", "Saving to your history"):
            assert stage in text
        assert page.locator(".hs-ind[role=progressbar]").is_visible() and page.locator(".hs-stages li.now").count() == 1
        assert "%" not in text and not re.search(r"\b(ETA|remaining|left|minutes?|seconds?)\b", text, re.I) and "Traceback" not in text and "frame-level" not in text
        assert "does not report its own progress" in text  # says why there is no estimate
        assert_fits(page, "processing")
        assert page.locator(".hs-stages li.done").count() >= 1  # completed stages are real: they were really finished
    finally:
        ctx.close()


@pytest.mark.parametrize("vw,container", [(390, 240), (390, 320), (390, None), (1280, None)])
def test_results_screen_content_order_and_fit(browser, servers, clip, vw, container):
    ctx, page = open_page(browser, servers("blob").url, vw, "light", height=900)
    try:
        constrain(page, container)
        journey_to_results(page, clip)
        text = inner(page)
        img = page.locator(".hs-app .hs-media img").first
        assert img.evaluate("i => i.complete && i.naturalWidth > 0")  # the annotated representative frame really loaded
        assert "Representative frame" in text and page.locator(".hs-tile").count() == 4
        for t in ("Raw detection", "Above threshold 0.50", "Supported view", "Validated accuracy", "Not evaluated"):
            assert t in text, t
        y = lambda loc: loc.first.bounding_box()["y"]  # noqa: E731
        rep, zipb, new = (page.get_by_role("button", name=re.compile(n)).first for n in ("View report", r"Download results", "New analysis"))
        assert y(img) < y(page.locator(".hs-tiles")) < y(rep)  # frame first, then the four measures, then the actions
        assert rep.is_visible() and zipb.is_visible() and new.is_visible()
        assert max(b.bounding_box()["height"] for b in (rep, zipb, new)) >= 44 and min(b.bounding_box()["height"] for b in (rep, zipb, new)) >= 44
        vid = page.locator(".hs-app video").first
        assert vid.is_visible() and vid.get_attribute("controls") is not None and vid.get_attribute("playsinline") is not None  # playback needs no click to appear
        page.wait_for_timeout(800)
        assert vid.evaluate("v => v.readyState >= 1 && v.videoWidth > 0")  # the browser decoded the embedded video
        assert "Saved automatically" in text and "/content" not in text and "/tmp" not in text and "/work/" not in text  # no filesystem path as primary interaction
        assert page.locator(".hs-svg").count() == 0  # heavy detail is not drawn until opened
        assert_fits(page, "results")
        assert not page.errors, page.errors
    finally:
        ctx.close()


# ------------------------------------------------------------------ report, downloads, sections
@pytest.mark.parametrize("container", (240, 390))
def test_view_report_renders_inside_the_app_without_any_download(browser, servers, clip, container):
    ctx, page = open_app(browser, servers, 390, container=container)
    try:
        downloads = []
        page.on("download", lambda d: downloads.append(d))
        journey_to_results(page, clip)
        page.get_by_role("button", name=re.compile("View report")).click()
        page.wait_for_selector(".hs-kv")
        t = inner(page)
        for must in ("Report", "The four measures, kept separate", "Raw detection", "Supported view", "Validated accuracy", "Not evaluated", "Raw model confidence over time",
                     "Coverage per landmark", "Limits", "Research prototype", "no health, pain, activity or normality inference"):
            assert must.lower() in t.lower(), must
        assert page.locator(".hs-svg").is_visible() and page.locator(".hs-bars").is_visible()
        assert_fits(page, "report")
        page.wait_for_timeout(500)
        assert downloads == []  # rendered in the interface: nothing was downloaded, no file was opened
        assert page.get_by_role("button", name=re.compile(r"Download results")).first.is_visible()  # the ZIP stays one tap away
        page.get_by_role("button", name=re.compile("Back to results")).first.click()
        page.wait_for_selector(".hs-tiles")
    finally:
        ctx.close()


def test_downloads_work_in_a_real_browser_and_are_what_they_claim_to_be(browser, servers, clip, tmp_path):
    ctx, page = open_app(browser, servers, 390)
    try:
        journey_to_results(page, clip)
        with page.expect_download(timeout=60_000) as dl:
            page.get_by_role("button", name=re.compile(r"Download results")).first.click()
        z = tmp_path / "got.zip"
        dl.value.save_as(str(z))
        assert re.fullmatch(r"hamstersense_clip-[0-9a-f]{10}_\d{8}-\d{6}.*\.zip", dl.value.suggested_filename), dl.value.suggested_filename
        import zipfile

        names = zipfile.ZipFile(z).namelist()
        assert z.read_bytes()[:2] == b"PK" and "MANIFEST.json" in names and any(n.endswith("pose.csv") for n in names)
        page.wait_for_selector("text=Download started")
        page.get_by_role("button", name=re.compile("More downloads")).click()
        with page.expect_download(timeout=60_000) as dl2:
            page.get_by_role("button", name=re.compile("Download annotated video")).click()
        v = tmp_path / "a.mp4"
        dl2.value.save_as(str(v))
        assert v.stat().st_size > 1000 and b"ftyp" in v.read_bytes()[:64]
        with page.expect_download(timeout=120_000) as dl3:
            page.get_by_role("button", name=re.compile("Download full report")).click()
        r = tmp_path / "r.html"
        dl3.value.save_as(str(r))
        assert r.read_text()[:200].lower().startswith("<!doctype html") and "<video" not in r.read_text()
        assert visible_screen(page) == ["results"]
    finally:
        ctx.close()


@pytest.mark.parametrize("container", (240, 390))
def test_detail_sections_open_on_demand_and_fit(browser, servers, clip, container):
    ctx, page = open_app(browser, servers, 390, container=container)
    try:
        journey_to_results(page, clip)
        assert page.locator(".hs-svg").count() == 0 and page.locator("pre").count() == 0
        page.get_by_role("button", name=re.compile("Detailed charts")).click()
        page.wait_for_selector(".hs-svg")
        assert page.locator(".hs-bars .row").count() >= 3 and "Neither is accuracy" in inner(page)
        page.get_by_role("button", name=re.compile("Review frames")).click()
        page.wait_for_timeout(400)
        page.get_by_role("button", name=re.compile("Technical details")).click()
        page.wait_for_selector("text=Technical details are shown in English")
        page.get_by_role("button", name=re.compile("Scientific status")).click()
        page.wait_for_selector("text=NOT EVALUATED")
        page.get_by_role("button", name=re.compile("Original video")).click()
        page.wait_for_timeout(500)
        assert_fits(page, "all sections open")
        page.get_by_role("button", name=re.compile("Detailed charts")).click()  # closes again
        page.wait_for_timeout(300)
        assert not page.locator(".hs-svg").first.is_visible()
    finally:
        ctx.close()


# ------------------------------------------------------------------ errors and recovery
@pytest.mark.parametrize("container", (240, None))
def test_an_unusable_file_gives_a_plain_error_on_the_upload_screen_and_the_next_video_works(browser, servers, clip, tmp_path, container):
    ctx, page = open_app(browser, servers, 390, container=container)
    try:
        bad = tmp_path / "notes.txt"
        bad.write_bytes(b"not a video" * 30)
        choose_answers(page)
        pick_file(page, bad)
        page.wait_for_selector(".hs-banner.bad", timeout=60_000)
        t = inner(page)
        assert visible_screen(page) == ["upload"] and "That didn’t work" in t and "Nothing from this attempt was kept" in t
        assert "Traceback" not in t.split("Technical details")[0]  # the trace is only behind the collapsed details
        assert_fits(page, "error")
        assert not page.get_by_role("button", name=PICK).first.is_disabled()  # recovery: answers are kept, choose another video
        pick_file(page, clip)
        wait_results(page)
        assert visible_screen(page) == ["results"] and page.locator(".hs-banner.bad").count() == 0
    finally:
        ctx.close()


def test_drawing_failure_after_inference_keeps_the_zip_downloadable_and_can_be_redrawn(browser, servers, clip, tmp_path):
    ctx, page = open_app(browser, servers, 390, mode="blob+fail-once")
    try:
        journey_to_results(page, clip)
        assert "could not be drawn" in inner(page) and page.locator(".hs-tiles").is_visible()  # the rest of the page is intact
        redraw = page.get_by_role("button", name=re.compile("Redraw results"))
        assert redraw.is_visible()
        with page.expect_download(timeout=60_000) as dl:  # the ZIP is available although drawing failed
            page.get_by_role("button", name=re.compile(r"Download results")).first.click()
        assert dl.value.suggested_filename.endswith(".zip")
        page.get_by_role("button", name=re.compile("View report")).click()  # the report fails once too: contained, with a way back
        page.wait_for_selector("text=could not be drawn")
        assert page.get_by_role("button", name=re.compile(r"Download results")).first.is_visible()
        page.get_by_role("button", name=re.compile("Back to results")).first.click()
        redraw.click()
        page.wait_for_selector(".hs-app .hs-media img")
        assert page.locator(".hs-app .hs-media img").first.evaluate("i => i.complete && i.naturalWidth > 0") and not redraw.is_visible()
        page.get_by_role("button", name=re.compile("View report")).click()
        page.wait_for_selector(".hs-kv")
        assert "The four measures" in inner(page)
        assert not page.errors, page.errors
    finally:
        ctx.close()


def test_new_analysis_returns_to_upload_and_asks_everything_again(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390)
    try:
        journey_to_results(page, clip)
        page.get_by_role("button", name=re.compile("New analysis")).click()
        page.wait_for_selector(".hs-drop")
        assert visible_screen(page) == ["upload"]
        assert page.get_by_role("button", name=PICK).first.is_disabled()  # no silent carry-over of the camera view or consents
        assert page.locator(".hs-app select").nth(0).evaluate("s => s.selectedIndex") == 0
        assert not page.locator(".hs-app .widget-checkbox input[type=checkbox]").first.is_checked()
    finally:
        ctx.close()


def test_client_side_status_names_the_file_and_its_size_immediately(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+slow")
    try:
        choose_answers(page)
        with page.expect_file_chooser() as fc:
            page.get_by_role("button", name=PICK).first.click()
        fc.value.set_files(str(clip))
        seen = page.wait_for_function("() => { const b = document.querySelector('.hs-clientstatus'); if (b && b.style.display === 'block') window.__seen = b.textContent; return window.__seen || false; }",
                                      polling="raf", timeout=5000).json_value()  # the box disappears with the Upload screen, so it is read the moment it shows
        assert "phone.mp4" in seen and re.search(r"\d+(\.\d)? (KB|MB)", seen) and "Keep this screen open" in seen
        wait_results(page)
    finally:
        ctx.close()


def test_demo_is_separate_labelled_and_needs_no_consent(browser, servers):
    ctx, page = open_app(browser, servers, 390)
    try:
        demo = page.get_by_role("button", name="Run the demo")
        assert not demo.is_disabled() and page.get_by_role("button", name=PICK).first.is_disabled()
        assert "not your video" in inner(page)
        demo.click()
        wait_results(page)
        assert "DEMO" in inner(page) and visible_screen(page) == ["results"]
    finally:
        ctx.close()


# ------------------------------------------------------------------ language
def test_italian_is_chosen_automatically_and_can_be_switched_by_hand(browser, servers, clip):
    ctx, page = open_app(browser, servers, 390, mode="blob+it")
    try:
        assert "Analizza un video" in inner(page) and page.locator("button.hs-lang.hs-on").inner_text() == "IT"
        assert_fits(page, "italian upload")
        page.locator(".hs-app select").nth(0).select_option(index=2)
        page.get_by_role("button", name="EN", exact=True).click()
        page.wait_for_selector("text=Analyse a video")
        assert page.locator(".hs-app select").nth(0).evaluate("s => s.selectedIndex") == 2  # the answer survives the switch
        assert page.locator(".hs-app select").nth(0).evaluate("s => s.options[s.selectedIndex].text.replace(/\\u00a0/g, ' ')") == "Fixed, side view"
        page.get_by_role("button", name="IT", exact=True).click()
        page.wait_for_selector("text=Analizza un video")
        choose_answers(page)
        pick_file(page, clip)
        wait_results(page)
        t = inner(page)
        assert "Analisi completata" in t and "Rilevamento grezzo" in t and "Vista supportata" in t and "Accuratezza validata" in t and "Non valutata" in t
        assert_fits(page, "italian results")
        for name in ("Vedi il report", "Scarica i risultati", "Nuova analisi"):
            assert page.get_by_role("button", name=re.compile(name)).first.is_visible(), name
        page.get_by_role("button", name="EN", exact=True).click()  # switching on the results screen keeps the analysis
        page.wait_for_selector("text=Analysis finished")
        assert page.get_by_role("button", name=re.compile("Download results")).first.is_visible() and page.locator(".hs-tiles").is_visible()
        page.get_by_role("button", name="IT", exact=True).click()
        page.get_by_role("button", name=re.compile("Vedi il report")).click()
        page.wait_for_selector("text=Le quattro misure")
        assert "NON VALUTATA" in inner(page)
        assert_fits(page, "italian report")
    finally:
        ctx.close()


def test_the_default_language_is_english_when_the_browser_language_is_unknown(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="blob")
    try:
        assert "Analyse a video" in inner(page) and page.locator("button.hs-lang.hs-on").inner_text() == "EN"
    finally:
        ctx.close()


# ------------------------------------------------------------------ Colab-style native uploader (faked): primary path and fallbacks
def test_native_uploader_path_runs_end_to_end(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="native-ok")
    try:
        choose_answers(page)
        page.get_by_role("button", name=PICK).first.click()
        wait_results(page)
        assert visible_screen(page) == ["results"]
    finally:
        ctx.close()


def test_native_uploader_failure_is_shown_and_reveals_the_fallbacks(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="native-fail")
    try:
        choose_answers(page)
        page.get_by_role("button", name=PICK).first.click()
        page.wait_for_selector(".hs-banner.bad", timeout=30_000)
        assert "file chooser could not be used" in inner(page)
        assert page.get_by_role("button", name="Use this file").is_visible()  # "Other ways to add a video" opened by itself
        assert_fits(page, "native failure")
    finally:
        ctx.close()


def test_native_uploader_cancel_is_acknowledged(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="native-cancel")
    try:
        choose_answers(page)
        page.get_by_role("button", name=PICK).first.click()
        page.wait_for_selector("text=No video was selected", timeout=30_000)
        assert visible_screen(page) == ["upload"]
    finally:
        ctx.close()

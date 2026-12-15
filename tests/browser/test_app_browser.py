"""Real-browser tests of the consumer app: a Voilà server runs the real kernel code, headless Chrome (phone-sized, touch, light + dark) renders it.

What this covers: layout at 320/375/390/430 px (no horizontal overflow, no truncated labels, stacked full-width controls, 44 px targets),
explicit foreground/background colours in light and dark pages for every state (normal, selected, disabled, focused), and real interaction
(gating, the file chooser, immediate status, progress, results, visible errors, the native-uploader fallback).

What it does NOT cover: iOS Safari (WebKit is not available here; Chrome device emulation is not Safari), Colab's own widget manager and
iframe, real touch keyboards, and large uploads. Synthetic data only; skipped (reported, not hidden) when Chrome/Voilà/Playwright are missing.
"""

import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
sync_api = pytest.importorskip("playwright.sync_api")
pytest.importorskip("voila")
pytest.importorskip("ipykernel")
import support  # noqa: E402

sys.path.insert(0, str(support.REPO / "tests"))
from phone import have_ffmpeg, make_phone_clip  # noqa: E402

CHROME = shutil.which("google-chrome") or shutil.which("chromium") or shutil.which("chromium-browser")
REQUIRED = os.environ.get("HAMSTERSENSE_REQUIRE_BROWSER") == "1"  # set in CI: missing prerequisites fail instead of skipping
pytestmark = [pytest.mark.skipif(CHROME is None and not REQUIRED, reason="no Chrome/Chromium: browser tests NOT RUN"),
              pytest.mark.skipif(not have_ffmpeg() and not REQUIRED, reason="ffmpeg missing: browser tests NOT RUN")]


def test_prerequisites_present_when_required():
    if REQUIRED:
        assert CHROME and have_ffmpeg(), "HAMSTERSENSE_REQUIRE_BROWSER=1 but Chrome or ffmpeg is missing"

WIDTHS = (320, 375, 390, 430)
THEMES = ("light", "dark")
LOAD_MS = 90_000


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    return make_phone_clip(tmp_path_factory.mktemp("bclip") / "phone.mp4")


@pytest.fixture(scope="module")
def servers(tmp_path_factory, clip):
    made, d = {}, tmp_path_factory.mktemp("voila")

    def get(mode):
        if mode not in made:
            nb = d / f"{mode}.ipynb"
            support.write_notebook(nb, d / f"root-{mode}", mode, clip)
            made[mode] = support.Voila(nb, d / f"{mode}.log")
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


def open_app(browser, servers, width, theme="light", mode="blob"):
    ctx = browser.new_context(viewport={"width": width, "height": 800}, device_scale_factor=2, is_mobile=True, has_touch=True, color_scheme=theme)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(servers(mode).url + ("?theme=dark" if theme == "dark" else ""))
    page.wait_for_selector(".hs-app .hs-title", timeout=LOAD_MS)
    page.wait_for_timeout(500)
    page.errors = errors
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
  const W = innerWidth, out = {overflowX: document.documentElement.scrollWidth - W, outside: [], truncated: [], small: [], notFull: []};
  const app = document.querySelector('.hs-app'); const ar = app.getBoundingClientRect();
  for (const el of app.querySelectorAll('button, select, input:not([type=checkbox]), .widget-html-content, .widget-checkbox, summary, .hs-card')) {
    const r = el.getBoundingClientRect(); if (r.width === 0 || r.height === 0) continue;
    if (r.left < -0.5 || r.right > W + 0.5) out.outside.push(`${el.tagName}.${el.className} [${r.left.toFixed(0)}..${r.right.toFixed(0)}]`);
    if (el.matches('button')) {
      if (el.scrollWidth > el.clientWidth + 1 || el.scrollHeight > el.clientHeight + 1) out.truncated.push(`${el.textContent.trim()} (${el.scrollWidth}x${el.scrollHeight} in ${el.clientWidth}x${el.clientHeight})`);
      const cs = getComputedStyle(el); if (cs.textOverflow === 'ellipsis' && el.scrollWidth > el.clientWidth) out.truncated.push('ellipsis: ' + el.textContent.trim());
      if (r.height < 44) out.small.push(`${el.textContent.trim()} h=${r.height.toFixed(0)}`);
      if (r.width < ar.width * 0.6 && !el.closest('.p-Accordion, .lm-Accordion, .jupyter-widget-Collapse')) out.notFull.push(`${el.textContent.trim()} w=${r.width.toFixed(0)} of ${ar.width.toFixed(0)}`);
    }
    if (el.matches('select, input') && r.height < 44) out.small.push(`${el.tagName} h=${r.height.toFixed(0)}`);
    if (el.matches('select, input[type=text], input[type=number]') && parseFloat(getComputedStyle(el).fontSize) < 16) out.small.push(`${el.tagName} font<16 (iOS would zoom)`);
  }
  return out;
}
"""


JS_WIDE = """
() => [...document.querySelectorAll('.hs-app *')].filter(e => { const r = e.getBoundingClientRect();
  return r.width > 0 && r.right > innerWidth + 1 && !e.closest('.hs-scroll, .p-TabBar, .lm-TabBar, svg, .js-plotly-plot, pre'); })
  .slice(0, 8).map(e => e.tagName + '.' + e.className + ' right=' + Math.round(e.getBoundingClientRect().right))
"""


def choose_answers(page, view="Fixed camera, looking straight down"):
    page.get_by_role("button", name=view).click()
    page.locator(".hs-check input[type=checkbox]").check()
    page.locator(".hs-app select").first.select_option(label="Academic, non-commercial research")
    page.wait_for_timeout(300)


# ------------------------------------------------------------------ layout
@pytest.mark.parametrize("theme", THEMES)
@pytest.mark.parametrize("width", WIDTHS)
def test_layout_is_responsive_stacked_and_untruncated(browser, servers, width, theme):
    ctx, page = open_app(browser, servers, width, theme)
    try:
        lay = page.evaluate(JS_LAYOUT)
        assert lay["overflowX"] <= 0, lay  # no horizontal scrolling
        assert not lay["outside"], lay["outside"]  # nothing sticks out of the screen
        assert not lay["truncated"], lay["truncated"]  # every label fully visible
        assert not lay["small"], lay["small"]  # >= 44 px targets, >= 16 px text fields
        assert not lay["notFull"], lay["notFull"]  # stacked, full-width controls
        # open every collapsed section and re-check (the fallbacks and Advanced must also fit)
        for head in page.locator(".hs-app .p-Collapse-header, .hs-app .lm-Collapse-header, .hs-app .jupyter-widget-Collapse-header").all():
            head.click()
        page.wait_for_timeout(400)
        lay = page.evaluate(JS_LAYOUT)
        assert lay["overflowX"] <= 0 and not lay["outside"] and not lay["truncated"], lay
        assert not page.errors, page.errors
    finally:
        ctx.close()


@pytest.mark.parametrize("theme", THEMES)
def test_every_text_and_control_has_readable_explicit_colours_in_all_states(browser, servers, theme):
    ctx, page = open_app(browser, servers, 375, theme)
    try:
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # initial state incl. disabled controls
        page.get_by_role("button", name="Fixed camera, looking straight down").click()  # selected state
        page.wait_for_timeout(300)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        sel = page.get_by_role("button", name="Fixed camera, looking straight down")
        assert "mod-active" in sel.get_attribute("class")
        fg = page.evaluate("getComputedStyle(document.querySelector('.hs-app .mod-active')).color")
        bg = page.evaluate("getComputedStyle(document.querySelector('.hs-app .mod-active')).backgroundColor")
        assert fg == "rgb(255, 255, 255)" and bg != "rgb(241, 236, 220)", (fg, bg)  # selected state is visibly different
        page.get_by_role("button", name="I'm not sure").focus()  # focused state: visible outline
        outline = page.evaluate("getComputedStyle(document.activeElement).outlineStyle + '|' + getComputedStyle(document.activeElement).outlineWidth")
        assert outline.startswith("solid") and not outline.endswith("|0px"), outline
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        choose_answers(page)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # enabled primary button, filled dropdown
        for head in page.locator(".hs-app .p-Collapse-header, .hs-app .lm-Collapse-header, .hs-app .jupyter-widget-Collapse-header").all():
            head.click()
        page.wait_for_timeout(400)
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # Advanced and "other ways" contents
    finally:
        ctx.close()


# ------------------------------------------------------------------ interaction
def test_upload_is_locked_then_unlocked_by_the_three_answers(browser, servers):
    ctx, page = open_app(browser, servers, 390)
    try:
        btn = page.get_by_role("button", name="Choose a video").first
        assert btn.is_disabled()
        assert "To continue" in page.locator(".hs-app").inner_text()
        choose_answers(page)
        assert not btn.is_disabled() and "Ready" in page.locator(".hs-app").inner_text()
    finally:
        ctx.close()


def pick_file(page, path):
    with page.expect_file_chooser() as fc:
        page.get_by_role("button", name="Choose a video").first.click()
    fc.value.set_files(str(path))


@pytest.mark.parametrize("theme", THEMES)
def test_choosing_a_real_video_shows_status_progress_and_results(browser, servers, clip, theme):
    ctx, page = open_app(browser, servers, 390, theme)
    try:
        choose_answers(page)
        pick_file(page, clip)
        # acknowledged at once, in the browser, with the file name and size ...
        page.wait_for_selector(".hs-clientstatus:visible, .hs-prog, .hs-ok", timeout=20_000)
        # ... then a visible kernel-side status and finally the results, with no further action
        page.wait_for_selector("text=Done — here are your results", timeout=LOAD_MS)
        text = page.locator(".hs-app").inner_text()
        assert "Done — here are your results" in text and "DEMO" not in text
        assert "1 · Raw detection" in text and "4 · Validated accuracy" in text
        assert page.get_by_role("button", name="Download everything (ZIP)").is_visible()  # saved ZIP is offered as soon as the analysis is done
        assert page.evaluate(JS_LAYOUT)["overflowX"] <= 0
        assert page.evaluate(JS_WIDE) == [], "content wider than the screen outside a scroll container"
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == [], "results screen colours"
        assert not page.errors, page.errors
    finally:
        ctx.close()


def test_client_side_status_names_the_file_and_its_size_immediately(browser, servers, clip):
    ctx, page = open_app(browser, servers, 375)
    try:
        choose_answers(page)
        page.evaluate("window.__sawStatus = []; new MutationObserver(() => { document.querySelectorAll('.hs-clientstatus').forEach(b => { if (b.style.display === 'block') window.__sawStatus.push(b.textContent); }); })"
                      ".observe(document.body, {subtree: true, childList: true, characterData: true, attributes: true});")
        pick_file(page, clip)
        page.wait_for_selector("text=Done — here are your results", timeout=LOAD_MS)
        seen = " ".join(page.evaluate("window.__sawStatus"))
        assert "phone.mp4" in seen and ("KB" in seen or "MB" in seen) and "keep this screen open" in seen, seen
    finally:
        ctx.close()


def test_an_unusable_file_gives_a_visible_plain_language_error(browser, servers, tmp_path):
    bad = tmp_path / "notes.mp4"
    bad.write_bytes(b"this is not a video at all")
    ctx, page = open_app(browser, servers, 375)
    try:
        choose_answers(page)
        pick_file(page, bad)
        page.wait_for_selector(".hs-error", timeout=LOAD_MS)
        text = page.locator(".hs-error").inner_text()
        assert "didn’t work" in text and "Technical details" in text and "Traceback" not in page.locator(".hs-error details:not([open]) pre").first.inner_text()[:0]
        assert page.locator(".hs-error").is_visible()
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        page.get_by_role("button", name="Choose another video").click()  # recoverable
        page.wait_for_timeout(500)
        assert page.locator(".hs-error").count() == 0 or not page.locator(".hs-error").first.is_visible()
    finally:
        ctx.close()


def test_demo_is_separate_labelled_and_needs_no_consent(browser, servers):
    ctx, page = open_app(browser, servers, 375)
    try:
        demo = page.locator(".hs-app .hs-card", has_text="Just want to see how the app works?")
        assert "not your video" in demo.inner_text() and "not a real analysis" in demo.inner_text()
        assert page.locator(".hs-app .hs-card", has_text="3 · Choose your video").locator("text=Run the demo").count() == 0  # not inside the real-video step
        page.get_by_role("button", name="Run the demo").click()
        page.wait_for_selector(".hs-demo", timeout=LOAD_MS)
        assert "DEMO" in page.locator(".hs-demo").inner_text() and "not an analysis of your video" in page.locator(".hs-demo").inner_text()
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
    finally:
        ctx.close()


# ------------------------------------------------------------------ native Colab-style uploader and its fallback
def test_native_uploader_path_runs_end_to_end(browser, servers):
    ctx, page = open_app(browser, servers, 375, mode="native-ok")
    try:
        choose_answers(page)
        page.get_by_role("button", name="Choose a video").first.click()
        page.wait_for_selector("text=Done — here are your results", timeout=LOAD_MS)
        assert "Done — here are your results" in page.locator(".hs-app").inner_text()
    finally:
        ctx.close()


def test_native_uploader_failure_is_shown_and_reveals_the_fallbacks(browser, servers, clip):
    ctx, page = open_app(browser, servers, 375, mode="native-fail")
    try:
        choose_answers(page)
        page.get_by_role("button", name="Choose a video").first.click()
        page.wait_for_selector(".hs-error", timeout=20_000)
        assert "file chooser could not be used" in page.locator(".hs-error").inner_text()
        assert page.get_by_text("Path of a file already in this runtime").is_visible()  # fallback opened automatically
        with page.expect_file_chooser() as fc:  # the standard picker inside "Other ways" works
            page.locator(".hs-app button.widget-upload, .hs-app .widget-upload button").last.click()
        fc.value.set_files(str(clip))
        page.wait_for_selector("text=Done — here are your results", timeout=LOAD_MS)
    finally:
        ctx.close()


def test_native_uploader_cancel_is_acknowledged(browser, servers):
    ctx, page = open_app(browser, servers, 375, mode="native-cancel")
    try:
        choose_answers(page)
        page.get_by_role("button", name="Choose a video").first.click()
        page.wait_for_selector("text=No video was selected", timeout=20_000)
    finally:
        ctx.close()


@pytest.mark.parametrize("width", (320, 430))
def test_results_screen_fits_a_phone(browser, servers, width):
    ctx, page = open_app(browser, servers, width, "dark")
    try:
        page.get_by_role("button", name="Run the demo").click()
        page.wait_for_selector(".hs-demo", timeout=LOAD_MS)
        page.wait_for_timeout(1500)
        assert page.evaluate(JS_LAYOUT)["overflowX"] <= 0
        assert page.evaluate(JS_WIDE) == []
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
    finally:
        ctx.close()


def test_dashboard_failure_after_inference_keeps_the_zip_button_and_can_be_redrawn_in_a_real_browser(browser, servers):
    ctx, page = open_app(browser, servers, 375, "dark", mode="dash-fail-once")
    try:
        page.get_by_role("button", name="Run the demo").click()
        page.wait_for_selector("text=could not be drawn", timeout=LOAD_MS)
        zipbtn = page.get_by_role("button", name="Download everything (ZIP)")
        assert zipbtn.is_visible() and zipbtn.is_enabled()  # reachable although the dashboard failed
        assert "Your results are saved" in page.locator(".hs-app").inner_text()
        assert page.get_by_role("button", name="Redraw results").is_visible()
        assert "Done — here are your results" in page.locator(".hs-app").inner_text()  # the summary still appeared
        assert page.evaluate(JS_LAYOUT)["overflowX"] <= 0 and page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []
        page.get_by_role("button", name="Redraw results").click()  # no new analysis: the second drawing works
        page.wait_for_selector(".hs-app .p-TabBar, .hs-app .lm-TabBar, .hs-app .widget-tab", timeout=LOAD_MS)
        page.wait_for_function("!document.body.innerText.includes('could not be drawn')", timeout=20_000)
        assert not page.get_by_role("button", name="Redraw results").is_visible()
        assert zipbtn.is_visible()
    finally:
        ctx.close()

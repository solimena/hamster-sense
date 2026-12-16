"""Real-browser tests of round 10 (headless Chrome through Voilà): the consumer home dashboard, profile form, daily check-in and diary on phone widths.

NOT covered: real iPhone Safari, Colab's widget manager and iframe scrolling, the real Google Drive and the real DeepLabCut model. Synthetic data only.
"""
import re

import pytest
from playwright.sync_api import expect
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

WIDTHS = (320, 390, 430)


def assert_fits(page, what=""):
    _assert_fits(page, what)
    assert not page.errors, page.errors


def btn(page, name):
    return page.locator(".hs-app button", has_text=re.compile(name)).first


def create_profile(page, name="Pip"):
    btn(page, "^Create profile").click()
    page.locator(".hs-app input[type=text]").first.fill(name)
    btn(page, "^Save profile").click()
    expect(page.locator(".hs-app .hs-profile")).to_be_visible()


@pytest.mark.parametrize("width", WIDTHS)
def test_first_launch_is_the_consumer_home_and_fits(browser, servers, width):
    ctx, page = open_app(browser, servers, width, mode="blob+home")
    try:
        t = inner(page)
        assert "Create your hamster" in t and btn(page, "^Create profile").is_visible()
        assert "Analyse a video" in t or btn(page, "Expert section").is_visible()
        assert "threshold" not in t.lower() and "sha" not in t.lower().split()
        assert_fits(page, f"empty home {width}")
        bad = page.evaluate(JS_CONTRAST, [4.5, 3.0])
        assert not bad, bad
    finally:
        ctx.close()


@pytest.mark.parametrize("width", WIDTHS)
def test_dashboard_shows_overall_light_ten_areas_and_three_or_fewer_key_lines(browser, servers, width):
    ctx, page = open_app(browser, servers, width, mode="blob+home")
    try:
        create_profile(page)
        t = inner(page)
        assert "Pip" in t and "Overall observation" in t and "Not enough information" in t and "Based on 0 of 10 areas" in t
        for area in ("Mobility and gait", "Posture and balance", "Respiratory patterns", "Activity and resting patterns", "Eyes, ears and facial appearance",
                     "Coat and physical condition", "Feeding and hydration", "Weight evolution", "Behavioural changes", "Elimination habits"):
            assert area in t, area
        assert page.locator(".hs-app .hs-dom").count() == 10 and page.locator(".hs-app .hs-key").count() <= 3
        assert "healthy" not in t.lower()
        # the overall light and the first action are visible without scrolling on a 900 px tall phone viewport
        box = page.locator(".hs-app .hs-overall").bounding_box()
        assert box and box["y"] + box["height"] < 900, box
        assert_fits(page, f"home with profile {width}")
        assert page.evaluate(JS_CONTRAST, [4.5, 3.0]) == []  # every traffic-light chip and tag is readable
    finally:
        ctx.close()


def test_checkin_turns_lights_and_a_warning_sign_turns_red_with_vet_advice(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="blob+home")
    try:
        create_profile(page)
        btn(page, "^Daily check-in").click()
        expect(page.locator(".hs-app", has_text="Nothing noticed").first).to_be_visible()
        assert_fits(page, "check-in screen")
        nothing = page.locator(".hs-app .widget-checkbox", has_text=re.compile("Nothing noticed"))
        for i in range(6):
            nothing.nth(i).locator("input[type=checkbox]").check()
        btn(page, "^Save check-in").click()
        expect(page.locator(".hs-app .hs-overall")).to_be_visible()
        assert "hs-l-green" in page.locator(".hs-app .hs-overall").get_attribute("class")
        assert "healthy" not in inner(page).lower()
        btn(page, "^Daily check-in").click()
        page.locator(".hs-app .widget-checkbox label", has_text=re.compile("^Laboured, noisy")).click()
        btn(page, "^Save check-in").click()
        expect(page.locator(".hs-app .hs-overall.hs-l-red")).to_be_visible()
        t = inner(page)
        assert "See a veterinarian" in t and "Laboured, noisy" in t
        assert_fits(page, "red dashboard")
    finally:
        ctx.close()


def test_diary_weight_and_note_are_saved_and_listed(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="blob+home")
    try:
        create_profile(page)
        btn(page, "^Diary").click()
        num = page.locator(".hs-app input[type=number]").first
        num.fill("22.5")
        btn(page, "^Save weight").click()
        expect(page.locator(".hs-app", has_text="Weight saved.").first).to_be_visible()
        page.locator(".hs-app textarea").first.fill("ate well")
        btn(page, "^Save note").click()
        expect(page.locator(".hs-app", has_text="Note saved.").first).to_be_visible()
        t = inner(page)
        assert "Weight 22.5 g" in t and "ate well" in t and "owner-reported" in t
        assert_fits(page, "diary")
    finally:
        ctx.close()


def test_expert_section_reaches_the_analysis_screen_and_home_returns(browser, servers):
    ctx, page = open_app(browser, servers, 390, mode="blob+home")
    try:
        create_profile(page)
        btn(page, "Expert section").click()
        btn(page, "^Analyse a video").click()
        expect(page.locator(".hs-app .hs-drop")).to_be_visible()
        btn(page, "^Home").click()
        expect(page.locator(".hs-app .hs-profile")).to_be_visible()
        assert_fits(page, "back at home")
    finally:
        ctx.close()


def test_a_new_screen_starts_at_its_top_after_scrolling_down(browser, servers):
    """Headless Chrome through Voilà only. Colab's output iframe and iOS Safari scrolling are NOT verified by this test."""
    ctx, page = open_app(browser, servers, 390, mode="blob+home")
    try:
        create_profile(page)
        top = "() => document.querySelector('.hs-app .hs-brandname').getBoundingClientRect().top"
        page.locator(".hs-app button", has_text="Edit profile").scroll_into_view_if_needed()
        page.wait_for_timeout(200)
        assert page.evaluate(top) < -20, page.evaluate(top)  # the top bar has scrolled out of view
        btn(page, "^Edit profile").click()
        page.wait_for_timeout(800)
        assert page.evaluate(top) > -2  # the new screen starts with its top bar visible
    finally:
        ctx.close()

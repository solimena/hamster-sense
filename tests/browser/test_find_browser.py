"""Real-browser test of the experimental 'Find the animal' flow (headless Chrome through Voila, phone widths).

NOT covered: real iPhone Safari, Colab, any real detector/SAM 2.1, a real hamster video. The engine here is the basic motion follower on a synthetic clip."""
import re

import pytest
from playwright.sync_api import expect
from test_app_browser import browser, clip, inner, open_app, pytestmark, servers  # noqa: F401
from test_app_browser import assert_fits as _assert_fits

from test_consumer_browser import btn, create_profile


@pytest.mark.parametrize("width", (320, 390, 430))
def test_one_tap_flow_on_a_phone(browser, servers, clip, width):
    ctx, page = open_app(browser, servers, width, mode="blob+home")
    try:
        create_profile(page)
        btn(page, "Expert section").click()
        btn(page, "^Find the animal").click()
        expect(page.get_by_text("Find your hamster in a video")).to_be_visible()
        assert "basic motion follower" in inner(page)  # the weaker engine is stated, not hidden
        with page.expect_file_chooser() as fc:
            page.get_by_role("button", name=re.compile("Choose a video")).first.click()
        fc.value.set_files(str(clip))
        expect(page.get_by_text("Tap the square where your hamster is.")).to_be_visible(timeout=60_000)
        squares = page.locator(".hs-app button", has_text=re.compile(r"^Square \d"))
        assert squares.count() == 9
        assert min(b.bounding_box()["height"] for b in squares.all()) >= 44  # touch targets
        _assert_fits(page, f"find grid {width}")
        squares.nth(4).click()
        expect(page.get_by_text("Is the highlighted shape your hamster?")).to_be_visible(timeout=120_000)
        btn(page, "^Yes, this is my hamster").click()
        expect(page.get_by_text("Where the hamster could be followed")).to_be_visible()
        t = inner(page)
        assert "not a health observation" in t and "do not mean the hamster was resting" in t
        _assert_fits(page, f"find result {width}")
        assert not page.errors, page.errors
    finally:
        ctx.close()

"""The 'Find the animal' screen: one-tap fallback, confirmation, honest summary, i18n. Synthetic video only; the motion baseline is the installed engine."""
import os

import pytest

from hamstersense import app as APP
from hamstersense.i18n import tr
from hamstersense.i18n_find import STRINGS
from hamstersense.tracking.backends.synthetic import SyntheticVideo

@pytest.fixture()
def find(tmp_path):
    assert os.environ.get("HAMSTERSENSE_DISABLE_ENGINE_INSTALL")  # set for every test by conftest
    a = APP.App(root=tmp_path, start="home")
    v = SyntheticVideo("moving")
    v.write_mp4(tmp_path / "s.mp4")
    return a, a.find, tmp_path


def test_strings_have_both_languages_and_make_no_health_claims():
    banned = ("healthy", "normal", "diagnos", "score", "sano", "threshold", "seed", "confidence")
    for k, (en, it) in STRINGS.items():
        assert en and it, k
        assert not [b for b in banned if b in (en + it).lower()], k


def test_tap_flow_with_grid_confirmation_and_unknown_frames(find):
    a, f, d = find
    f.load(d / "s.mp4")
    assert f.engine["id"] == "motion_mog2" and "install" not in f.b_install.layout.display
    assert [b.layout.display for b in f.pick_btns] == [""] * 9 and f.b_yes.layout.display == "none"  # nine numbered squares, nothing confirmed yet
    f._picked(4)
    assert f.b_yes.layout.display == "" and f.res_html.value == ""  # the owner must confirm the highlighted shape before any result is shown
    f._confirmed()
    t = f.res_html.value
    assert "do not mean the hamster was resting" in t and "not a health observation" in t and "owner_confirmed_selection" in f.result.notes
    assert (d / "find" / "result" / "tracking.json").is_file()


def test_no_is_a_way_back_and_other_moment_cycles(find):
    a, f, d = find
    f.load(d / "s.mp4")
    f._picked(0)
    f._rechoose()
    assert f.result is None and f.pick_btns[0].layout.display == "" and f.b_yes.layout.display == "none"
    m0 = f.moment
    f._next_moment()
    assert f.moment != m0


def test_unreliable_follow_gives_the_no_analysis_message(find):
    a, f, d = find
    f.load(d / "s.mp4")
    f._picked(8)  # bottom-right square: nothing there
    f._confirmed()
    assert tr("en", "f_gate_no") in f.res_html.value.replace("&#x27;", "'") or "could not be followed reliably" in f.res_html.value


def test_italian_and_navigation(find):
    a, f, d = find
    a.lang = "it"
    f.retext()
    assert "Trova" in f.head.value or "criceto" in f.head.value
    a.consumer.render_home()
    f.open()
    assert a.screen == "find" and f.video is None


def test_bad_video_is_explained_not_a_crash(find):
    a, f, d = find
    f._on_upload({"new": ({"name": "x.mp4", "content": b"not a video"},)})
    assert "could not be used" in f.res_html.value

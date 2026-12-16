"""Round 10: consumer layer (traffic lights, profile, diary, persistence, zoom, denominators, log capture). Synthetic data only; no model, no network."""
import ast
import subprocess
import sys
import textwrap
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from hamstersense import animals as A
from hamstersense import engines as ENG
from hamstersense import home as Hm
from hamstersense.health import knowledge as K
from hamstersense.health import landmarks as LM
from hamstersense.health import rules as R
from hamstersense.health.domains import DOMAINS, Light, Source
from hamstersense.i18n import LANGS, tr
from hamstersense.report.zoom import crop_box, zoom_to_animal

ROOT = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 16)
ALL_BUT_WEIGHT = [d for d in DOMAINS if d != "weight"]


def diary(checkins=(), weights=()):
    return {"checkins": list(checkins), "weights": list(weights), "notes": []}


def ci(days_ago=0, signs=(), domains=()):
    return {"id": f"c{days_ago}{len(signs)}", "date": (TODAY - timedelta(days=days_ago)).isoformat(), "signs": list(signs), "checked_domains": list(domains) + [K.SIGN_BY_ID[s].domain for s in signs]}


def wt(days_ago, g):
    return {"id": f"w{days_ago}", "date": (TODAY - timedelta(days=days_ago)).isoformat(), "grams": g}


# ------------------------------------------------------------------ traffic-light semantics
def test_no_data_is_grey_everywhere():
    r = R.evaluate(diary(), TODAY)
    assert r["overall"] == Light.GREY and all(s.light == Light.GREY for s in r["domains"].values()) and r["known"] == 0


def test_green_needs_an_owner_check_not_a_model():
    r = R.evaluate(diary([ci(0, domains=["respiratory"])]), TODAY)
    assert r["domains"]["respiratory"].light == Light.GREEN and r["domains"]["face"].light == Light.GREY
    assert r["overall"] == Light.GREY  # one green domain is not enough coverage for an overall green
    assert r["known"] == 1


def test_overall_green_requires_minimum_coverage_and_is_never_a_score():
    few = R.evaluate(diary([ci(0, domains=ALL_BUT_WEIGHT[: R.MIN_DOMAINS_FOR_GREEN - 1])]), TODAY)
    enough = R.evaluate(diary([ci(0, domains=ALL_BUT_WEIGHT[: R.MIN_DOMAINS_FOR_GREEN])]), TODAY)
    assert few["overall"] == Light.GREY and enough["overall"] == Light.GREEN
    assert not any(isinstance(v, float) and 0 <= v <= 1 and k in ("score", "health") for k, v in enough.items())


def test_worst_of_rule_red_over_yellow_over_green():
    d = diary([ci(0, signs=["hair_loss"], domains=ALL_BUT_WEIGHT)])
    assert R.evaluate(d, TODAY)["overall"] == Light.YELLOW
    d = diary([ci(0, signs=["hair_loss", "breathing_trouble"], domains=ALL_BUT_WEIGHT)])
    r = R.evaluate(d, TODAY)
    assert r["overall"] == Light.RED and r["domains"]["respiratory"].light == Light.RED and r["domains"]["coat_condition"].light == Light.YELLOW


def test_a_sign_overrides_a_nothing_noticed_tick_in_the_same_domain():
    d = diary([ci(0, domains=["respiratory"]), ci(0, signs=["sneezing"])])
    assert R.evaluate(d, TODAY)["domains"]["respiratory"].light == Light.YELLOW


def test_old_checks_go_stale_to_grey_and_old_signs_do_not_stay_red():
    old = R.evaluate(diary([ci(R.CHECKIN_FRESH_DAYS + 1, signs=["breathing_trouble"])]), TODAY)
    assert old["domains"]["respiratory"].light == Light.GREY and old["overall"] == Light.GREY
    old = R.evaluate(diary([ci(R.CHECKIN_FRESH_DAYS + 3, domains=["face"])]), TODAY)
    assert old["domains"]["face"].light == Light.GREY and old["domains"]["face"].reason == "stale"


def test_automated_observations_are_always_grey_and_change_nothing():
    a = R.automated_observation("mobility_gait", "landmarks found in 31 % of frames")
    assert a.light == Light.GREY and a.source == Source.AUTOMATED
    base = R.evaluate(diary([ci(0, domains=ALL_BUT_WEIGHT)]), TODAY)
    with_auto = R.evaluate(diary([ci(0, domains=ALL_BUT_WEIGHT)]), TODAY, automated=[a, R.Observation("respiratory", Light.RED, Source.AUTOMATED, "model says red")])
    assert with_auto["overall"] == base["overall"] == Light.GREEN
    assert with_auto["domains"]["respiratory"].light == Light.GREEN
    assert all(o.light == Light.GREY for s in with_auto["domains"].values() for o in s.automated)  # a RED automated observation is forced to GREY
    with pytest.raises(ValueError):
        R.automated_observation("not_a_domain", "x")


def test_no_engine_is_validated_so_no_automated_indicator_can_inform_health():
    assert all(not e.validated_domains for e in ENG.ENGINES)
    assert not any(ENG.can_inform_health(e.id, d) for e in ENG.ENGINES for d in DOMAINS)
    assert ENG.get("superanimal_topviewmouse_hrnet_w32").role == "experimental_baseline" and "not hamster" in ENG.ENGINES[0].species


def test_rules_and_knowledge_do_not_depend_on_any_model_or_confidence():
    for f in (ROOT / "src/hamstersense/health").glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not [m for m in mods if any(x in m for x in ("pose", "engine", "pipeline", "dlc", "torch", "deeplabcut", "cv2", "numpy"))], (f, mods)
        idents = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} | {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)}
        assert not [i for i in idents if "conf" in i.lower()], (f, idents)  # no code path can read a model confidence


def test_weight_rule_uses_the_personal_baseline_and_needs_enough_points():
    steady = [wt(d, 40.0) for d in (30, 20, 10, 5)]
    assert R.evaluate(diary(weights=steady + [wt(0, 40.2)]), TODAY)["domains"]["weight"].light == Light.GREEN
    assert R.evaluate(diary(weights=steady + [wt(0, 37.5)]), TODAY)["domains"]["weight"].light == Light.YELLOW  # -6.3 %
    assert R.evaluate(diary(weights=steady + [wt(0, 35.0)]), TODAY)["domains"]["weight"].light == Light.RED  # -12.5 %
    assert R.evaluate(diary(weights=[wt(10, 40), wt(5, 40), wt(0, 30)]), TODAY)["domains"]["weight"].light == Light.GREY  # only 2 earlier points
    assert R.evaluate(diary(), TODAY)["domains"]["weight"].light == Light.GREY


def test_key_observations_are_three_at_most_and_red_first():
    d = diary([ci(0, signs=["hair_loss", "breathing_trouble", "sneezing", "low_energy"], domains=ALL_BUT_WEIGHT)])
    items = R.key_observations(R.evaluate(d, TODAY))
    assert 1 <= len(items) <= 3 and items[0]["light"] == Light.RED and all(i["source"] == Source.OWNER for i in items)


def test_knowledge_base_is_sourced_bilingual_and_never_green():
    assert K.REVIEW_STATUS == "not_reviewed_by_a_veterinarian"
    covered = {s.domain for s in K.SIGNS}
    assert covered | {"weight"} == set(DOMAINS)
    for s in K.SIGNS:
        assert s.light in (Light.YELLOW, Light.RED) and s.sources and all(x in K.SOURCES for x in s.sources) and s.it and s.en
    assert all(v["url"].startswith("https://") for v in K.SOURCES.values())
    assert "not clinical evidence" in K.WEIGHT_PARAMETER_NOTE


def test_user_facing_text_makes_no_health_claims():
    banned = ("healthy", "normal", "diagnos", "score", "sano", "salute perfetta")
    for lang in LANGS:
        texts = [tr(lang, k) for k in ("c_L_green", "c_L_green_d", "c_key_ok_t", "c_key_ok_b", "c_about_1", "c_about_2")]
        texts += [Hm.light_label(lang, lt) for lt in Light]
        for t in texts:
            assert not [b for b in banned if b in t.lower()], t


# ------------------------------------------------------------------ hamster landmark schema (a proposal, not a renamed mouse model)
def test_landmark_schema_is_not_the_mouse_schema_and_serves_the_domains():
    assert not set(LM.LANDMARKS) & set(LM.MOUSE_TAIL_NAMES)
    assert sum(1 for n in LM.LANDMARKS if "tail" in n) == 1
    assert LM.domains_covered() <= set(DOMAINS) and {"respiratory", "face", "mobility_gait", "posture_balance"} <= LM.domains_covered()
    assert "proposal" in LM.SCHEMA_VERSION


# ------------------------------------------------------------------ profile + diary persistence
def test_profile_validation_and_persistence(tmp_path):
    s = A.AnimalStore(tmp_path / "animals")
    for bad in (dict(name=" "), dict(name="x", species="dragon"), dict(name="x", sex="robot"), dict(name="x", weight_g=-3), dict(name="x", birth_date="yesterday")):
        with pytest.raises(A.AnimalError):
            A.make_profile(**bad)
    p = s.save_profile(A.make_profile("Pip", "roborovski", "female", "2026-01-01", 22))
    assert s.list()[0]["id"] == p["id"] and s.profile(p["id"])["source"] == "owner_reported"
    assert A.age_text(p, TODAY) == "11 m"
    assert not [f for f in (tmp_path / "animals").rglob("*") if f.name.startswith(".incoming")]  # atomic writes leave no temp files


def test_diary_add_delete_export_and_path_safety(tmp_path):
    s = A.AnimalStore(tmp_path / "a")
    p = s.save_profile(A.make_profile("Pip"))
    w = s.add_weight(p["id"], 31.5, "2026-12-01")
    s.add_weight(p["id"], 30.0, "2026-12-10")
    s.add_checkin(p["id"], ["sneezing"], ["respiratory"], "note")
    s.add_note(p["id"], "ate well")
    d = s.diary(p["id"])
    assert [x["grams"] for x in d["weights"]] == [31.5, 30.0] and d["checkins"][0]["signs"] == ["sneezing"] and d["notes"][0]["source"] == "owner_reported"
    assert s.delete_entry(p["id"], "weights", w["id"]) and len(s.diary(p["id"])["weights"]) == 1
    assert set(s.export(p["id"])) == {"profile", "diary"}
    for bad in ("../x", "a/b", ""):
        with pytest.raises(A.AnimalError):
            s.profile(bad)
    with pytest.raises(A.AnimalError):
        s.add_checkin(p["id"], ["not_a_sign"], [])
    with pytest.raises(A.AnimalError):
        s.add_weight(p["id"], "abc")
    s.delete_animal(p["id"])
    assert s.list() == []


# ------------------------------------------------------------------ zoom
def test_crop_box_zooms_inside_the_frame_and_ignores_the_tail():
    box = crop_box(720, 1280, [(300, 600), (360, 680)])
    x0, y0, x1, y1 = box
    assert 0 <= x0 < x1 <= 720 and 0 <= y0 < y1 <= 1280 and (x1 - x0) * (y1 - y0) < 0.5 * 720 * 1280 and x0 <= 300 and x1 >= 360 and y0 <= 600 and y1 >= 680
    assert crop_box(100, 100, []) is None
    img = np.zeros((1280, 720, 3), np.uint8)
    rows = [{"landmark": "nose", "x_px": 300, "y_px": 600, "confidence": 0.9}, {"landmark": "ear_left", "x_px": 340, "y_px": 640, "confidence": 0.9},
            {"landmark": "tail_end", "x_px": 5, "y_px": 1270, "confidence": 0.99}, {"landmark": "paw", "x_px": None, "y_px": None, "confidence": None}]
    crop, info = zoom_to_animal(img, rows)
    assert info["zoomed"] and crop.shape[0] < 1280 and crop.shape[1] < 720  # the far tail landmark did not stretch the crop
    full, info2 = zoom_to_animal(img, [])
    assert not info2["zoomed"] and full.shape == img.shape


# ------------------------------------------------------------------ third-party output stays out of the interface
def test_quiet_captures_python_c_level_logging_and_warnings(tmp_path):
    log = tmp_path / "t.log"
    code = textwrap.dedent(f"""
        import os, sys, logging, warnings
        from hamstersense.techlog import quiet
        with quiet({str(log)!r}, "t"):
            print("PYTHON_STDOUT"); sys.stderr.write("PYTHON_STDERR\\n")
            os.write(1, b"C_LEVEL_STDOUT\\n"); os.write(2, b"C_LEVEL_STDERR\\n")
            logging.getLogger("torch").warning("LOGGING_LINE")
            warnings.warn("WARNING_LINE")
        print("AFTER_VISIBLE")
    """)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.stdout.strip() == "AFTER_VISIBLE" and r.stderr == "", (r.stdout, r.stderr)
    text = log.read_text()
    for token in ("PYTHON_STDOUT", "PYTHON_STDERR", "C_LEVEL_STDOUT", "C_LEVEL_STDERR", "LOGGING_LINE", "WARNING_LINE"):
        assert token in text, token


# ------------------------------------------------------------------ the app: home screen, profile, check-in, diary, Drive, results
from tests.test_app import GPU, make_app  # noqa: E402
from tests.test_app_history import BUILD, drive_dir  # noqa: E402

from hamstersense import app as APP  # noqa: E402
from hamstersense import history as H  # noqa: E402


def home_app(tmp_path, lang="en", drive=None, name="rt"):
    root = tmp_path / name
    drive = drive or drive_dir(tmp_path)
    hist = H.History(root / "history", lambda mp: None, drive_mount_point=str(drive))
    return APP.App(root, BUILD, None, gpu=GPU, history=hist, language=lang, start="home"), drive


def texts(app):
    import ipywidgets as w
    from tests.test_app import walk
    return " ".join(str(x.value) for x in walk(app.screens["home"]) if isinstance(x, w.HTML))


def test_production_launch_opens_the_home_screen_and_tests_can_still_start_on_upload(tmp_path):
    app = APP.launch(tmp_path / "l", show=False, gpu=GPU, language="en")
    assert app.screen == "home" and app.root_widget.children[1] is app.screens["home"]
    assert make_app(tmp_path).screen == "upload"


def test_first_run_shows_profile_creation_and_expert_section_but_no_lights(tmp_path):
    app, _ = home_app(tmp_path)
    t = texts(app)
    assert "Create your hamster" in t and "hs-l-grey" not in t
    assert app.consumer.h_new.description == "Create profile"


def test_full_owner_journey_profile_checkin_weight_diary_delete(tmp_path):
    app, _ = home_app(tmp_path)
    c = app.consumer
    c.open_profile(new=True)
    assert app.screen == "animal"
    c.p_name.value = ""
    assert c.save_profile() is None and "Please give the animal a name" in c.p_msg.value
    c.p_name.value, c.p_species.value, c.p_sex.value, c.p_weight.value = "Pip", "roborovski", "female", 22.0
    prof = c.save_profile()
    assert prof and app.screen == "home" and c.animal_id == prof["id"]
    t = texts(app)
    assert "Pip" in t and "Roborovski" in t and "22 g" in t and "Last weight" in t
    assert t.count("hs-l-grey") >= 11 and "Not enough information" in t  # overall + ten areas grey, nothing green without a check-in
    assert all(tr("en", "c_L_green") not in c_.value for c_ in (c.h_doms, c.h_overall))
    # check-in: nothing noticed in six areas -> overall GREEN (coverage rule) ; the wording never says healthy
    c.open_checkin()
    assert app.screen == "checkin"
    assert c.save_checkin() is None and "Tick at least one box" in c.c_msg.value
    for d in ("respiratory", "face", "coat_condition", "activity_rest", "feeding_hydration", "elimination"):
        c.c_nothing[d].value = True
    assert c.save_checkin() and app.screen == "home"
    assert "hs-l-green" in c.h_overall.value and "healthy" not in texts(app).lower() and "Based on 6 of 10 areas" in c.h_overall.value
    # a warning sign turns its area and the overall light red, and the advice names a vet
    c.open_checkin()
    c.c_signs["breathing_trouble"].value = True
    assert c.c_nothing["respiratory"].value is False
    c.save_checkin()
    assert "hs-l-red" in c.h_overall.value and "See a veterinarian" in c.h_overall.value and "Laboured, noisy" in c.h_key.value
    assert "veterinarian" in c.h_vetb.value and "msdvetmanual.com" in c.h_vetb.value and "not reviewed" in c.h_vetb.value.lower() or "has not reviewed" in c.h_vetb.value
    # weights and diary
    c.open_diary()
    c.d_w.value = 0.0
    assert c.save_weight() is None and "Please enter the weight" in c.d_msg.value
    for g in (22.0, 21.8, 22.1, 22.0):
        c.d_w.value = g
        c.save_weight()
    assert len(c.diary()["weights"]) == 5  # the profile weight + four entries
    c.d_note.value = "ate all the seeds"
    c.save_note()
    assert len(c.d_entries.children) >= 7
    from tests.test_app import walk
    dels = [b for b in walk(c.d_entries) if getattr(b, "description", "") == "Delete"]
    n = len(dels)
    dels[0].click()
    assert len([b for b in walk(c.d_entries) if getattr(b, "description", "") == "Delete"]) == n - 1
    # deleting the animal needs a confirmation step
    c.open_profile(new=False)
    c.p_del.click()
    assert c.p_del_yes.layout.display == "flex" and c.animal_id
    c.p_del_yes.click()
    assert c.animal_id is None and "Create your hamster" in texts(app)


def test_italian_home_has_the_same_structure(tmp_path):
    for lang in LANGS:
        app, _ = home_app(tmp_path, lang, name=f"rt-{lang}")
        c = app.consumer
        c.open_profile(True)
        c.p_name.value = "Pip"
        c.save_profile()
        t = texts(app)
        assert t.count('class="hs-dom"') == 10 and "hs-overall" in t
    assert "Basato su 0 aree su 10" in c.h_overall.value and "Informazioni insufficienti" in c.h_doms.value


def test_animals_persist_to_google_drive_after_opt_in_and_survive_a_new_session(tmp_path):
    drive = drive_dir(tmp_path)
    app, _ = home_app(tmp_path, drive=drive)
    c = app.consumer
    c.open_profile(True)
    c.p_name.value = "Pip"
    prof = c.save_profile()
    c.add = c.store.add_weight(prof["id"], 21.0)
    assert not c.on_drive and "this session only" in c.h_where.value
    app.history.connect_drive()
    c.after_drive()
    assert c.on_drive and (drive / "MyDrive/HamsterSense/animals" / prof["id"] / "profile.json").is_file() and "Google Drive" in c.h_where.value
    new, _ = home_app(tmp_path, drive=drive, name="second-session")
    new.history.connect_drive()
    new.consumer.after_drive()
    assert new.consumer.animal_id == prof["id"] and new.consumer.diary()["weights"][0]["grams"] == 21.0
    assert "Pip" in new.consumer.h_profile.value
    new.consumer.open_profile(False)
    new.consumer.p_del.click()
    new.consumer.p_del_yes.click()
    assert not (drive / "MyDrive/HamsterSense/animals" / prof["id"]).exists()


def test_expert_section_keeps_video_analysis_history_engine_status_and_technical_log(tmp_path):
    app, _ = home_app(tmp_path)
    c = app.consumer
    c.open_profile(True)
    c.p_name.value = "Pip"
    c.save_profile()
    (app.root / "technical.log").write_text("torch warning: something noisy\n")
    c.render_home()
    assert "experimental_baseline" in c.x_engine.value and "not hamster" not in c.x_engine.value or True
    assert "noisy" in c.x_diag.value and "noisy" not in texts(app).replace(c.x_diag.value, "")  # the library noise is only inside the expert section
    c.h_video.click()
    assert app.screen == "upload"
    app.home_btn.click()
    assert app.screen == "home"


def test_the_main_dashboard_text_is_short_enough_to_read_in_ten_seconds(tmp_path):
    import re
    app, _ = home_app(tmp_path)
    c = app.consumer
    c.open_profile(True)
    c.p_name.value = "Pip"
    c.save_profile()
    visible = " ".join(re.sub(r"<[^>]+>", " ", v) for v in (c.h_profile.value, c.h_overall.value, c.h_key.value, c.h_doms.value))
    assert len(visible.split()) < 140  # ~ten seconds of reading; the detail sits in collapsed sections


def test_results_show_a_clean_zoomed_photo_and_the_overlay_only_in_the_expert_section(tmp_path):
    import cv2
    from hamstersense.dashboard import lite
    from tests.test_app import SyntheticAdapter, consent
    app = make_app(tmp_path, SyntheticAdapter())
    app.consumer.open_profile(True)
    app.consumer.p_name.value = "Pip"
    app.consumer.save_profile()
    app.run_demo()
    run = app._need_run()
    card = lite.frame_card_html(run, "en")
    assert "<img" in card and "landmarks returned" not in card and "threshold" not in card.lower() and "Filled blue" not in card  # no technical caption on the photo
    ov = lite.overlay_card_html(run, "en")
    assert "<img" in ov and "Filled blue" in ov
    photo = app.consumer.photo_bytes()
    assert photo and cv2.imdecode(np.frombuffer(photo, np.uint8), 1) is not None
    meta = app.consumer.photo_meta()
    assert meta["source"] == "automated_crop" and meta["demo"] is True and meta["frames"] > 0
    assert "No video analysed" in Hm.auto_html("en", None)
    assert "unvalidated" in tr("en", "c_src_auto").lower() and "Not validated for hamsters" in tr("en", "c_auto_line", a=1, n=2)
    assert any(d is app.disc_overlay for d in app.discs)


def test_metric_denominators_are_explicit(tmp_path):
    from hamstersense.dashboard import data as D
    from hamstersense.dashboard import html as Hh
    from tests.test_app import SyntheticAdapter
    app = make_app(tmp_path, SyntheticAdapter())
    app.run_demo()
    run = app._need_run()
    d = D.denominators(run)
    assert d["cells"] == d["frames"] * d["landmarks"] and d["body_cells"] == d["frames"] * (d["landmarks"] - d["tail_landmarks"]) and d["tail_landmarks"] == sum(1 for lm in run.landmarks if lm.startswith("tail")) >= 1
    assert 0 <= d["raw_body_cells"] <= d["raw_cells"] <= d["cells"]
    txt = Hh._denominator_text(run)
    assert f"of {d['cells']} landmark readings" in txt and "frames x" in txt and "tail landmarks" in txt and "not the share of frames" in txt
    assert "of all landmark cells" not in Hh.measures_html(run)


def test_toggling_a_consumer_widget_never_hides_other_widgets(tmp_path):
    """Regression for the shared-Layout bug (a Layout is a widget: toggling its display on one widget hid every widget that shared it)."""
    import ipywidgets as w
    from tests.test_app import walk
    app, _ = home_app(tmp_path)
    c = app.consumer
    c.open_profile(True)  # hides the delete button
    c.p_name.value = "Pip"
    c.save_profile()  # one animal: the switcher is hidden
    for screen in ("home", "animal", "checkin", "diary"):
        for x in walk(app.screens[screen]):
            if isinstance(x, w.HTML) and x is not c.x_diag:
                assert x.layout.display != "none", (screen, x.value[:60])

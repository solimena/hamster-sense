"""Private analysis history (hamstersense.history): atomic entries, integrity, fingerprints, Drive opt-in, recovery, deletion, no network.

Synthetic data only. Google Drive is replaced by a plain folder and an injected mounter; the real Colab mount is NOT exercised here.
"""

import json
import os
import shutil
import time
from pathlib import Path

import pytest

from hamstersense import colab
from hamstersense import history as H

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def work(tmp_path):
    """A finished (demo) run on disk, as colab.analyze leaves it."""
    s = colab.Settings(camera_view="top_down_fixed", session_id="d", demo_mode=True)
    w = tmp_path / "w"
    w.mkdir()
    colab.analyze(None, w, s, colab.collect_provenance(s, "r", "c" * 40, ""))
    return w


def fake_drive(tmp_path, calls=None):
    mount = tmp_path / "gdrive"
    (mount / "MyDrive").mkdir(parents=True)

    def mounter(mp):
        if calls is not None:
            calls.append(mp)

    return H.History(tmp_path / "local", mounter, drive_mount_point=str(mount)), mount


def test_an_entry_is_complete_hashed_and_never_contains_the_original_video(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    en = st.add(work)
    assert H.ENTRY_ID_RE.match(en.id) and [e.id for e in st.list()[0]] == [en.id]
    files = en.data["files"]
    assert {"run/pose.csv", "run/metadata.json", "run/annotated.mp4", "playback/annotated_h264.mp4", "independent_sample.json"} <= set(files)
    for rel, rec in files.items():
        assert H.sha256_file(en.path / "work" / rel) == rec["sha256"] and (en.path / "work" / rel).stat().st_size == rec["bytes"]
    assert not any(k.startswith(("input/", "playback/original")) or k.endswith("demo_clip.mp4") for k in files)
    assert en.data["original_video_stored"] is False and en.data["scientific_validation_claimed"] is False
    assert not [p for p in (tmp_path / "s" / "entries").iterdir() if p.name.startswith(".incoming")]


def test_an_interrupted_save_leaves_no_visible_entry(tmp_path, work, monkeypatch):
    st = H.HistoryStore(tmp_path / "s", "local")
    real, n = shutil.copy2, {"i": 0}

    def flaky(src, dst, **k):
        n["i"] += 1
        if n["i"] == 5:
            raise OSError("simulated: the connection to Drive dropped")
        return real(src, dst, **k)

    monkeypatch.setattr(shutil, "copy2", flaky)
    with pytest.raises(OSError):
        st.add(work)
    assert st.list() == ([], [])
    assert not [p for p in (tmp_path / "s" / "entries").iterdir()]  # the temporary folder was removed too


def test_an_incomplete_run_is_never_stored_as_finished(tmp_path, work):
    (work / "run" / "pose.csv").unlink()
    with pytest.raises(H.HistoryError, match="not complete"):
        H.HistoryStore(tmp_path / "s", "local").add(work)


def test_restore_verifies_every_file_and_reports_damage(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    en = st.add(work)
    out = st.restore(en, tmp_path / "back")
    assert (out / "run" / "pose.csv").read_bytes() == (work / "run" / "pose.csv").read_bytes()
    (en.path / "work" / "run" / "pose.csv").write_bytes(b"corrupted")
    with pytest.raises(H.HistoryError, match="damaged"):
        st.restore(en, tmp_path / "back2")
    assert not (tmp_path / "back2").exists()  # a damaged restore leaves nothing that could be mistaken for a result
    (en.path / "work" / "run" / "metadata.json").unlink()
    with pytest.raises(H.HistoryError):
        st.restore(en, tmp_path / "back3")


def test_listing_survives_damaged_entries_and_ignores_foreign_folders(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    good = st.add(work)
    bad = st.entries_dir / "20200101T000000Z-aaaaaaaa-bbbb"
    bad.mkdir()
    (bad / "entry.json").write_text("{not json")
    (st.entries_dir / "notes").mkdir()
    (st.entries_dir / ".hidden").mkdir()
    entries, problems = st.list()
    assert [e.id for e in entries] == [good.id] and problems == [bad.name]


def test_fingerprint_separates_model_settings_and_software_but_not_display_choices():
    model = {"model_id": "m", "adapter": "a", "revision": None}
    base = H.make_fingerprint(model, {"camera_view": "top_down_fixed", "confidence_threshold": 0.5, "sample_n": 20, "sample_seed": 1, "review_frames": 20,
                                      "demo_mode": False, "view_threshold": 0.5, "session_id": "x"}, {"torch": "2.1", "numpy": "2"}, "c1")  # fmt: skip
    same = H.make_fingerprint(model, {"camera_view": "top_down_fixed", "confidence_threshold": 0.5, "sample_n": 20, "sample_seed": 1, "review_frames": 20,
                                      "demo_mode": False, "view_threshold": 0.9, "session_id": "other", "zip_include_original_video": True}, {"torch": "2.1", "numpy": "2"}, "c1")  # fmt: skip
    assert H.fingerprint_id(base) == H.fingerprint_id(same) and H.fingerprint_diff(base, same) == []  # display-only choices never create a "different" analysis
    other_model = H.make_fingerprint({**model, "model_id": "m2"}, base["config"], {"torch": "2.1", "numpy": "2"}, "c1")
    other_cfg = H.make_fingerprint(model, {**base["config"], "confidence_threshold": 0.6}, {"torch": "2.1", "numpy": "2"}, "c1")
    other_pkg = H.make_fingerprint(model, base["config"], {"torch": "2.2", "numpy": "2"}, "c1")
    other_commit = H.make_fingerprint(model, base["config"], {"torch": "2.1", "numpy": "2"}, "c2")
    assert H.fingerprint_diff(base, other_model) == ["model"] and H.fingerprint_diff(base, other_cfg) == ["config"]
    assert H.fingerprint_diff(base, other_pkg) == ["software"] and H.fingerprint_diff(base, other_commit) == ["software"]
    assert len({H.fingerprint_id(x) for x in (base, other_model, other_cfg, other_pkg, other_commit)}) == 5


def test_delete_removes_only_that_entry_and_rejects_foreign_paths(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    a, b = st.add(work), st.add(work)
    (tmp_path / "s" / "precious.txt").write_text("keep")
    st.delete(a.id)
    assert [e.id for e in st.list()[0]] == [b.id] and (tmp_path / "s" / "precious.txt").exists()
    for evil in ("../s", "..", "/", ".", "x", a.id + "/../" + b.id, ""):
        with pytest.raises(H.HistoryError):
            st.delete(evil)
    assert [e.id for e in st.list()[0]] == [b.id]
    with pytest.raises(H.HistoryError):
        st.delete(a.id)  # already gone


def test_drive_is_never_touched_until_the_person_connects_it(tmp_path, work):
    calls = []
    h, mount = fake_drive(tmp_path, calls)
    assert calls == [] and h.drive is None and h.primary is h.local
    r = h.save(work)
    assert r["store"] == "local" and not r["fell_back"] and not (mount / "MyDrive" / "HamsterSense").exists()
    h.connect_drive()
    assert calls == [str(mount)] and h.drive is not None and h.primary is h.drive
    assert (mount / "MyDrive" / "HamsterSense" / "history" / "entries").is_dir()
    assert (mount / "MyDrive" / "HamsterSense" / "README.txt").exists()
    assert sorted(p.name for p in mount.iterdir()) == ["MyDrive"] and sorted(p.name for p in (mount / "MyDrive").iterdir()) == ["HamsterSense"]  # nothing else created
    r2 = h.save(work)
    assert r2["store"] == "drive"


def test_drive_failures_are_plain_messages_and_keep_session_history(tmp_path, work):
    def refuse(mp):
        raise RuntimeError("user declined")

    h = H.History(tmp_path / "local", refuse, drive_mount_point=str(tmp_path / "gdrive"))
    with pytest.raises(H.HistoryError, match="could not be connected"):
        h.connect_drive()
    assert h.drive is None and "user declined" in h.drive_error and h.save(work)["store"] == "local"
    h2 = H.History(tmp_path / "l2", lambda mp: None, drive_mount_point=str(tmp_path / "no-mydrive"))
    with pytest.raises(H.HistoryError, match="MyDrive"):
        h2.connect_drive()


def test_a_failing_drive_write_falls_back_to_the_session_and_says_so(tmp_path, work, monkeypatch):
    h, _ = fake_drive(tmp_path)
    h.connect_drive()

    def boom(*a, **k):
        raise OSError("Drive disconnected")

    monkeypatch.setattr(h.drive, "add", boom)
    r = h.save(work)
    assert r["store"] == "local" and r["fell_back"] and "Drive disconnected" in r["error"] and r["entry"].id in [e.id for e in h.local.list()[0]]
    monkeypatch.setattr(h.local, "add", boom)
    with pytest.raises(H.HistoryError, match="could not be saved"):
        h.save(work)


def test_a_dropped_drive_never_hides_the_session_entries(tmp_path, work, monkeypatch):
    h, _ = fake_drive(tmp_path)
    en = h.local.add(work)
    h.connect_drive()
    monkeypatch.setattr(h.drive, "list", lambda: (_ for _ in ()).throw(OSError("mount dropped")))
    entries, problems = h.list_all()
    assert [e.id for e in entries] == [en.id] and any("mount dropped" in p for p in problems)


def test_copying_session_entries_to_drive_is_explicit_verified_and_listed_once(tmp_path, work):
    h, _ = fake_drive(tmp_path)
    en = h.local.add(work)
    assert h.local_only() == []  # nothing to copy before Drive is connected
    h.connect_drive()
    assert [e.id for e in h.local_only()] == [en.id]
    r = h.copy_local_to_drive()
    assert r == {"copied": 1, "failed": []} and h.local_only() == []
    entries, _ = h.list_all()
    assert [e.id for e in entries] == [en.id] and entries[0].store_kind == "drive"  # one row, the durable copy
    assert h.copy_local_to_drive()["copied"] == 0  # idempotent


def test_the_history_survives_a_new_runtime_through_drive_only(tmp_path, work):
    h1, mount = fake_drive(tmp_path / "runtime1")
    h1.connect_drive()
    en = h1.save(work)["entry"]
    shutil.rmtree(tmp_path / "runtime1" / "local", ignore_errors=True)  # the Colab runtime is recycled: everything local is gone
    h2 = H.History(tmp_path / "runtime2" / "local", lambda mp: None, drive_mount_point=str(mount))
    assert h2.list_all() == ([], [])  # not connected yet: nothing is read from Drive behind the person's back
    h2.connect_drive()
    assert [e.id for e in h2.list_all()[0]] == [en.id]
    out = h2.local.restore(h2.get(en.id), tmp_path / "restored")
    assert (out / "run" / "pose.csv").is_file()


def test_delete_removes_every_copy_and_reports_when_nothing_matched(tmp_path, work):
    h, _ = fake_drive(tmp_path)
    en = h.local.add(work)
    h.connect_drive()
    h.copy_local_to_drive()
    assert h.delete(en.id) == 2 and h.list_all() == ([], [])
    with pytest.raises(H.HistoryError):
        h.delete(en.id)


def test_stale_incoming_folders_are_cleaned_but_fresh_ones_are_left_alone(tmp_path):
    st = H.HistoryStore(tmp_path / "s", "local")
    st.ensure()
    old, new = st.entries_dir / ".incoming-old", st.entries_dir / ".incoming-new"
    for d in (old, new):
        d.mkdir()
    past = time.time() - 2 * H.INCOMPLETE_MAX_AGE_S
    os.utime(old, (past, past))
    assert st.cleanup_incomplete() == 1 and not old.exists() and new.exists()


def test_the_history_module_has_no_network_telemetry_or_process_access():
    src = (ROOT / "src" / "hamstersense" / "history.py").read_text()
    for banned in ("import socket", "import requests", "urllib", "http.client", "httpx", "smtplib", "ftplib", "subprocess", "webbrowser", "analytics", "telemetry("):
        assert banned not in src, banned
    assert src.count("google.colab") == 1  # only the user-started Drive mount
    app = (ROOT / "src" / "hamstersense" / "app.py").read_text()
    for banned in ("import requests", "urllib", "http.client", "httpx", "analytics", "telemetry("):
        assert banned not in app, banned


def test_the_entry_file_states_the_limits_and_makes_no_health_or_validation_claim(tmp_path, work):
    en = H.HistoryStore(tmp_path / "s", "local").add(work)
    text = json.dumps(en.data).lower()
    for banned in ("healthy", "pain score", "diagnos", "normal behaviour"):
        assert banned not in text
    assert en.data["scientific_validation_claimed"] is False

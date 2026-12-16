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
    en = st.add(work, mode="full")
    assert H.ENTRY_ID_RE.match(en.id) and [e.id for e in st.list()[0]] == [en.id]
    files = en.data["files"]
    assert {"run/pose.csv.xz", "run/metadata.json.xz", "playback/annotated_h264.mp4", "independent_sample.json.xz", "representative.jpg"} <= set(files)
    assert "run/annotated.mp4" not in files  # one annotated video only: the playable copy, never both
    for rel, rec in files.items():
        assert H.sha256_file(en.path / "work" / rel) == rec["sha256"] and (en.path / "work" / rel).stat().st_size == rec["bytes"]
    assert not any(k.startswith(("input/", "playback/original")) or k.endswith("demo_clip.mp4") for k in files)
    assert en.data["original_video_stored"] is False and en.data["scientific_validation_claimed"] is False
    assert not [p for p in (tmp_path / "s" / "entries").iterdir() if p.name.startswith(".incoming")]


def test_an_interrupted_save_leaves_no_visible_entry(tmp_path, work, monkeypatch):
    st = H.HistoryStore(tmp_path / "s", "local")
    real, n = H._put, {"i": 0}

    def flaky(*a, **k):
        n["i"] += 1
        if n["i"] == 4:
            raise OSError("simulated: the connection to Drive dropped")
        return real(*a, **k)

    monkeypatch.setattr(H, "_put", flaky)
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
    (en.path / "work" / "run" / "pose.csv.xz").write_bytes(b"corrupted")
    with pytest.raises(H.HistoryError, match="damaged"):
        st.restore(en, tmp_path / "back2")
    assert not (tmp_path / "back2").exists()  # a damaged restore leaves nothing that could be mistaken for a result
    (en.path / "work" / "run" / "metadata.json.xz").unlink()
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


# ------------------------------------------------------------------------------------------------------------ storage modes (compact by default)
def test_compact_is_the_default_and_keeps_only_data_provenance_and_one_jpeg(tmp_path, work):
    en = H.HistoryStore(tmp_path / "s", "local").add(work)
    assert en.mode == "compact" and en.data["archive"]["mode"] == "compact"
    names = set(en.data["files"])
    assert names == {f"run/{n}.xz" for n in H.COMPACT_RUN_FILES if (work / "run" / n).is_file()} | {"representative.jpg"}
    stored = sorted(p.relative_to(en.path).as_posix() for p in en.path.rglob("*") if p.is_file())
    assert not any(x.endswith((".mp4", ".png", ".html", ".zip", ".pt", ".pth", ".h5", ".log")) for x in stored)
    assert not any("review_frames" in x or "independent" in x or "annotation" in x for x in stored)
    assert sum(x.endswith(".jpg") for x in stored) == 1
    a = en.data["archive"]
    assert "original_video" in a["not_kept"] and "annotated_video" in a["not_kept"] and "complete_logs" in a["not_kept"] and "generated_html_reports" in a["not_kept"]
    assert {"pose_coordinates", "confidence", "quality", "provenance", "source_sha256", "representative_frame"} <= set(a["kept"])
    assert en.data["original_video_stored"] is False


def test_coordinate_data_round_trips_byte_for_byte_and_a_wrong_hash_is_detected(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    en = st.add(work)
    out = st.restore(en, tmp_path / "back")
    for n in H.COMPACT_RUN_FILES:
        if (work / "run" / n).is_file():
            assert (out / "run" / n).read_bytes() == (work / "run" / n).read_bytes(), n  # lossless
    rec = en.data["files"]["run/pose.csv.xz"]
    assert rec["codec"] == "xz" and rec["bytes"] < rec["raw_bytes"] and rec["raw_sha256"]
    data = json.loads((en.path / "entry.json").read_text())
    data["files"]["run/pose.csv.xz"]["raw_sha256"] = "0" * 64
    (en.path / "entry.json").write_text(json.dumps(data))
    with pytest.raises(H.HistoryError, match="original data"):
        st.restore(st.get(en.id), tmp_path / "back2")


def test_overlays_are_redrawn_from_the_jpeg_and_the_pose_table_without_a_model(tmp_path, work):
    import cv2

    st = H.HistoryStore(tmp_path / "s", "local")
    en = st.add(work)
    out = st.restore(en, tmp_path / "back")
    assert not (en.path / "work" / "run" / "best_frame_overlay.png").exists() and (out / "run" / "best_frame_overlay.png").is_file()
    redrawn, original = cv2.imread(str(out / "run" / "best_frame_overlay.png")), cv2.imread(str(work / "run" / "best_frame_overlay.png"))
    assert redrawn.shape == original.shape
    assert float(abs(redrawn.astype(int) - original.astype(int)).mean()) < 6.0  # JPEG-level differences only
    assert en.data["archive"]["representative_frame"]["lossy"] is True


def test_full_archive_adds_media_and_the_estimate_is_the_exact_size(tmp_path, work):
    est = H.estimate_archive(work)
    assert est["full"] > est["compact"] and est["extra_for_full"] == est["full"] - est["compact"]
    st = H.HistoryStore(tmp_path / "s", "local")
    c, f = st.add(work, mode="compact"), st.add(work, mode="full")
    assert f.mode == "full" and f.bytes > c.bytes
    assert abs(c.bytes - est["compact"]) < 2048 and abs(f.bytes - est["full"]) < 2048  # estimate measured the same payload
    names = set(f.data["files"])
    assert "playback/annotated_h264.mp4" in names and any(n.startswith("run/review_frames/") for n in names) and "independent_sample.json.xz" in names
    assert not any(k.endswith("demo_clip.mp4") for k in names) and f.data["original_video_stored"] is False
    out = st.restore(f, tmp_path / "back")
    assert (out / "playback" / "annotated_h264.mp4").is_file() and (out / "independent_sample.json").is_file()
    assert not any(n.startswith("annotation_tool") for n in names) and (out / "annotation_tool.html").is_file()  # not stored twice: rebuilt from the frames


def test_usage_and_bulk_cleanup(tmp_path, work):
    h = H.History(tmp_path / "local")
    for i in range(3):
        h.save(work, {"finished_utc": f"2026-01-0{i + 1}T00:00:00+00:00"})  # three different analyses (the listing shows one analysis once)
        time.sleep(1.05)  # entry ids carry the second
    u = h.usage()
    assert u["drive"] is None and u["local"]["entries"] == 3 and u["local"]["bytes"] > 0
    assert u["local"]["bytes"] >= sum(e.bytes for e in h.list_all()[0]) - 3 * 8192
    ids = [e.id for e in h.list_all()[0]]
    r = h.cleanup(keep_latest=1)
    assert r["deleted"] == 2 and r["kept"] == 1 and r["freed_bytes"] > 0 and [e.id for e in h.list_all()[0]] == ids[:1]
    assert h.cleanup(keep_latest=0)["deleted"] == 1 and h.list_all() == ([], [])


def test_permanent_storage_receives_only_entries_never_temporary_artifacts(tmp_path, work):
    h, mount = fake_drive(tmp_path)
    h.connect_drive()
    (tmp_path / "rt" / "results").mkdir(parents=True)
    (tmp_path / "rt" / "results" / "hamstersense_x.zip").write_bytes(b"PK")  # a runtime ZIP is temporary
    h.save(work)
    files = [p.relative_to(mount).as_posix() for p in mount.rglob("*") if p.is_file()]
    assert files and all(f.startswith("MyDrive/HamsterSense/history/entries/") or f == "MyDrive/HamsterSense/README.txt" for f in files)
    assert not any(f.endswith((".zip", ".html", ".mp4", ".png")) for f in files)


def test_an_entry_from_the_first_schema_still_opens(tmp_path, work):
    st = H.HistoryStore(tmp_path / "s", "local")
    en = st.add(work, mode="full")
    data = json.loads((en.path / "entry.json").read_text())
    data["schema"] = "hamstersense.history_entry/1"
    data.pop("archive")
    (en.path / "entry.json").write_text(json.dumps(data))
    assert st.get(en.id).mode == "full" and st.list()[0]


def test_the_representative_jpeg_stays_within_its_size_budget_and_records_the_quality_used(tmp_path, work):
    import cv2
    import numpy as np

    noisy = np.random.default_rng(0).integers(0, 255, (1280, 720, 3), dtype=np.uint8)  # worst case for JPEG
    cv2.imwrite(str(work / "run" / "best_frame_raw.png"), noisy)
    en = H.HistoryStore(tmp_path / "s", "local").add(work)
    rep = en.data["archive"]["representative_frame"]
    size = en.data["files"]["representative.jpg"]["bytes"]
    assert rep["jpeg_quality"] in H.JPEG_QUALITIES and rep["lossy"] is True
    assert size <= H.JPEG_BUDGET_BYTES or rep["jpeg_quality"] == H.JPEG_QUALITIES[-1]  # lowered until it fits, never silently over budget
    assert rep["jpeg_quality"] < H.JPEG_QUALITIES[0]  # this much noise cannot fit at the first quality

"""Private analysis history: durable, per-analysis folders that survive a Colab disconnection when they live in the user's own Google Drive.

What this module is
-------------------
* A *store* is a folder (``<base>/entries/<entry-id>/``). Each analysis is one self-contained entry: ``entry.json`` plus a copy of the analysis files
  (``work/run``, the independent sample and its frames, the annotation tool, the browser-playable annotated video). There is **no shared database and
  no central index**: listing means reading the ``entry.json`` files, so a half-written or damaged entry can never corrupt the others.
* An entry becomes visible only when it is complete: it is written into a hidden ``.incoming-*`` folder and renamed into place as the last step.
* Two kinds of store: ``local`` (a folder in the Colab session, lost when the runtime is recycled) and ``drive`` (``MyDrive/HamsterSense/history`` in
  the user's Google Drive). Drive is **opt-in**: nothing is mounted until the user presses the button and approves Google's own consent prompt.
* Nothing here talks to a network. There is no telemetry, no upload, no shared or public storage. Google Drive access exists only through Colab's
  own mount, started by the user.

What is stored: the analysis files, 20-ish raw sample frames and an annotated copy of the video (so a history entry does contain image content from the
user's video). What is **never** stored: the original video file, the model weights, or anything about other people.

Duplicate detection compares the SHA-256 of the uploaded file and, separately, a *fingerprint* (model identity, analysis settings that change the output,
software versions), so "same video, different model/settings/software" is told apart from "same video, same everything".
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

SCHEMA = "hamstersense.history_entry/1"
ENTRY_ID_RE = re.compile(r"^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}-[0-9a-f]{4}$")
DRIVE_MOUNT = "/content/drive"
DRIVE_PARTS = ("MyDrive", "HamsterSense", "history")
REQUIRED_RUN_FILES = ("metadata.json", "pose.csv", "quality_frames.csv", "quality_summary.json")
# Settings that change what the analysis computes. view_threshold only changes what is drawn; session_id is derived; the rest are consent/export choices.
CONFIG_KEYS = ("camera_view", "confidence_threshold", "sample_n", "sample_seed", "review_frames", "demo_mode")
SOFTWARE_PACKAGES = ("hamstersense", "deeplabcut", "torch", "torchvision", "numpy", "opencv-python-headless", "pandas")
INCOMPLETE_MAX_AGE_S = 3600


class HistoryError(Exception):
    """A history problem with a plain-language message (never swallowed silently by the app)."""


def sha256_file(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, default=str)


# ---------------------------------------------------------------------------------------------------------------- fingerprint
def make_fingerprint(model: dict, settings: dict, packages: dict, commit: str) -> dict:
    """Identity of *how* an analysis was made. Equal fingerprint + equal video hash = the same analysis would be repeated."""
    return {
        "model": {"model_id": model.get("model_id"), "adapter": model.get("adapter"), "revision": model.get("revision") or "unrecorded"},
        "config": {k: settings.get(k) for k in CONFIG_KEYS},
        "software": {"hamstersense_commit": commit, "packages": {p: (packages or {}).get(p) for p in SOFTWARE_PACKAGES}},
    }


def fingerprint_id(fp: dict) -> str:
    return hashlib.sha256(canonical(fp).encode()).hexdigest()


def fingerprint_diff(a: dict, b: dict) -> list[str]:
    """Which groups differ: a subset of ``['model', 'config', 'software']`` (order fixed)."""
    return [g for g in ("model", "config", "software") if canonical((a or {}).get(g)) != canonical((b or {}).get(g))]


# ---------------------------------------------------------------------------------------------------------------- describing a run on disk
def _read_json(p: Path) -> dict | None:
    try:
        return json.loads(Path(p).read_text())
    except (OSError, ValueError):
        return None


def describe_run(work: Path) -> dict:
    """Everything an entry records, read back from the files of a finished run (so the history can never disagree with the exports).

    Raises ``HistoryError`` when the run is not complete: an unfinished run is never stored as a finished one.
    """
    work = Path(work)
    run = work / "run"
    missing = [f for f in REQUIRED_RUN_FILES if not (run / f).is_file()]
    if missing or not (run / "annotated.mp4").is_file():
        raise HistoryError("The analysis is not complete (missing: " + ", ".join(missing + ([] if (run / "annotated.mp4").is_file() else ["annotated.mp4"])) + ").")
    meta = _read_json(run / "metadata.json")
    if not meta:
        raise HistoryError("metadata.json could not be read.")
    prov = _read_json(run / "provenance_notebook.json") or {}
    conv = _read_json(run / "input_conversion.json")
    settings = prov.get("settings") or {}
    video = meta.get("video", {})
    model = meta.get("model", {})
    model_id = {"model_id": model.get("model_id"), "adapter": model.get("adapter"), "revision": model.get("revision")}
    demo = bool(settings.get("demo_mode"))
    fp = make_fingerprint(model_id, settings, prov.get("packages") or {}, prov.get("commit") or "unknown")
    return {
        "demo": demo,
        "video": {"sha256": (conv or {}).get("original_sha256"), "name": (conv or {}).get("original_file_name"), "bytes": (conv or {}).get("original_bytes"),
                  "converted": bool((conv or {}).get("converted")), "sha256_basis": "uploaded file bytes" if conv else None,
                  "frames": video.get("frame_count_decoded"), "duration_s": video.get("duration_s"), "width_px": video.get("width_px"),
                  "height_px": video.get("height_px")},  # fmt: skip
        "camera_view": meta.get("camera_view", {}),
        "scientific_inference": bool(model.get("is_scientific_inference")),
        "model": model_id,
        "settings": settings,
        "fingerprint": fp,
        "fingerprint_id": fingerprint_id(fp),
        "device": prov.get("device") or {"observed": "unknown", "basis": "not recorded by this run"},
        "finished_utc": (meta.get("processing") or {}).get("finished_utc"),
        "source_run": {"work_name": work.name, "finished_utc": (meta.get("processing") or {}).get("finished_utc")},
    }


# ---------------------------------------------------------------------------------------------------------------- entries and stores
@dataclass
class Entry:
    data: dict
    path: Path
    store_kind: str
    problems: list = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.data["entry_id"]

    @property
    def created(self) -> str:
        return self.data.get("created_utc", "")

    @property
    def sha(self) -> str | None:
        return (self.data.get("video") or {}).get("sha256")

    @property
    def bytes(self) -> int:
        return int(sum(f.get("bytes", 0) for f in (self.data.get("files") or {}).values()))


def _collect(work: Path) -> dict[str, Path]:
    """The allow-list of what a history entry keeps. The original video, normalised input copies, reports and caches are deliberately not on it."""
    out: dict[str, Path] = {}
    run = work / "run"
    for p in sorted(run.rglob("*")):
        if p.is_file():
            out[f"run/{p.relative_to(run).as_posix()}"] = p
    for name in ("independent_sample.json", "annotation_tool.html"):
        if (work / name).is_file():
            out[name] = work / name
    fr = work / "independent_frames"
    if fr.is_dir():
        for p in sorted(fr.rglob("*")):
            if p.is_file():
                out[f"independent_frames/{p.relative_to(fr).as_posix()}"] = p
    ann = work / "playback" / "annotated_h264.mp4"
    if ann.is_file():
        out["playback/annotated_h264.mp4"] = ann
    return out


class HistoryStore:
    def __init__(self, base: Path | str, kind: str, label: str = ""):
        self.base, self.kind, self.label = Path(base), kind, label or kind
        self.entries_dir = self.base / "entries"

    # -------- housekeeping
    def ensure(self) -> None:
        self.entries_dir.mkdir(parents=True, exist_ok=True)

    def cleanup_incomplete(self, max_age_s: float = INCOMPLETE_MAX_AGE_S, now: float | None = None) -> int:
        """Remove ``.incoming-*`` folders left by an interrupted save (our own temporary folders only, and only when old enough not to be in use)."""
        import time

        n = 0
        if not self.entries_dir.is_dir():
            return 0
        t = time.time() if now is None else now
        for d in self.entries_dir.iterdir():
            if d.name.startswith(".incoming-") and d.is_dir() and t - d.stat().st_mtime > max_age_s:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
        return n

    # -------- reading
    def list(self) -> tuple[list[Entry], list[str]]:
        """(entries newest first, names of folders that could not be read). Never raises for a damaged entry."""
        entries, bad = [], []
        if not self.entries_dir.is_dir():
            return entries, bad
        for d in sorted(self.entries_dir.iterdir()):
            if d.name.startswith(".") or not d.is_dir():
                continue
            if not ENTRY_ID_RE.match(d.name):
                continue
            data = _read_json(d / "entry.json")
            if not data or data.get("schema") != SCHEMA or data.get("entry_id") != d.name:
                bad.append(d.name)
                continue
            entries.append(Entry(data, d, self.kind))
        entries.sort(key=lambda e: e.created, reverse=True)
        return entries, bad

    def get(self, entry_id: str) -> Entry:
        self._check_id(entry_id)
        d = self.entries_dir / entry_id
        data = _read_json(d / "entry.json")
        if not data or data.get("entry_id") != entry_id:
            raise HistoryError("This history entry could not be read.")
        return Entry(data, d, self.kind)

    @staticmethod
    def _check_id(entry_id: str) -> None:
        if not ENTRY_ID_RE.match(entry_id or ""):
            raise HistoryError("Invalid history entry id.")

    # -------- writing
    def add(self, work: Path, extra: dict | None = None, now: Callable[[], datetime] | None = None) -> Entry:
        """Copy a finished run into a new entry. Atomic: the entry appears only when every file is copied and its hash recorded."""
        work = Path(work)
        info = describe_run(work)
        files = _collect(work)
        stamp = (now() if now else datetime.now(timezone.utc)).astimezone(timezone.utc)
        sha = info["video"]["sha256"]
        entry_id = f"{stamp:%Y%m%dT%H%M%SZ}-{(sha or '0' * 8)[:8]}-{uuid.uuid4().hex[:4]}"
        self.ensure()
        tmp = self.entries_dir / f".incoming-{uuid.uuid4().hex}"
        try:
            manifest = {}
            for rel, src in files.items():
                dst = tmp / "work" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                manifest[rel] = {"sha256": sha256_file(dst), "bytes": dst.stat().st_size}
            data = {"schema": SCHEMA, "entry_id": entry_id, "created_utc": stamp.isoformat(), **info, "files": manifest,
                    "original_video_stored": False, "scientific_validation_claimed": False}  # fmt: skip
            if extra:
                data.update(extra)
            (tmp / "entry.json").write_text(json.dumps(data, indent=2, sort_keys=True))
            os.replace(tmp, self.entries_dir / entry_id)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return Entry(data, self.entries_dir / entry_id, self.kind)

    def restore(self, entry: Entry, dest: Path) -> Path:
        """Copy an entry's analysis files into a fresh local work folder and verify every file against the recorded SHA-256. Returns ``dest``."""
        dest = Path(dest)
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        try:
            for rel, rec in (entry.data.get("files") or {}).items():
                src = entry.path / "work" / rel
                if not src.is_file():
                    raise HistoryError(f"A file of this saved analysis is missing: {rel}")
                out = dest / rel
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, out)
                if out.stat().st_size != rec["bytes"] or sha256_file(out) != rec["sha256"]:
                    raise HistoryError(f"A file of this saved analysis is damaged: {rel}")
        except Exception:
            shutil.rmtree(dest, ignore_errors=True)
            raise
        return dest

    def delete(self, entry_id: str) -> None:
        """Delete one entry (only an entry folder of this store; the path is validated)."""
        self._check_id(entry_id)
        d = (self.entries_dir / entry_id).resolve()
        if d.parent != self.entries_dir.resolve() or not d.is_dir():
            raise HistoryError("That history entry does not exist.")
        shutil.rmtree(d)

    def copy_entry_from(self, other: "HistoryStore", entry: Entry) -> Entry:
        """Copy one entry between stores, keeping its id and recorded hashes; verified before it becomes visible."""
        self._check_id(entry.id)
        if (self.entries_dir / entry.id).exists():
            return self.get(entry.id)
        self.ensure()
        tmp = self.entries_dir / f".incoming-{uuid.uuid4().hex}"
        try:
            for rel, rec in (entry.data.get("files") or {}).items():
                src = entry.path / "work" / rel
                dst = tmp / "work" / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                if sha256_file(dst) != rec["sha256"]:
                    raise HistoryError(f"Copy verification failed for {rel}")
            shutil.copy2(entry.path / "entry.json", tmp / "entry.json")
            os.replace(tmp, self.entries_dir / entry.id)
        except Exception:
            shutil.rmtree(tmp, ignore_errors=True)
            raise
        return self.get(entry.id)


# ---------------------------------------------------------------------------------------------------------------- Drive (explicit opt-in)
def default_drive_mounter(mount_point: str) -> None:
    """Colab's own Google Drive mount. Google shows its consent prompt; nothing happens without the user's approval."""
    from google.colab import drive  # type: ignore[import-not-found]

    drive.mount(mount_point)


class History:
    """The person's history across a session-local store and (after explicit authorisation) their own Google Drive."""

    def __init__(self, local_base: Path | str, drive_mounter: Callable[[str], None] | None = None, drive_mount_point: str = DRIVE_MOUNT):
        self.local = HistoryStore(local_base, "local", "this session")
        self.drive: HistoryStore | None = None
        self.drive_error: str | None = None
        self._mounter = drive_mounter or default_drive_mounter
        self.mount_point = drive_mount_point
        self.local.cleanup_incomplete()

    # -------- Drive
    def connect_drive(self) -> HistoryStore:
        """Mount the user's Drive (their consent prompt) and open ``MyDrive/HamsterSense/history``. Raises HistoryError with a plain message."""
        try:
            self._mounter(self.mount_point)
            my = Path(self.mount_point) / DRIVE_PARTS[0]
            if not my.is_dir():
                raise HistoryError("Google Drive was connected, but the 'MyDrive' folder was not found.")
            base = Path(self.mount_point).joinpath(*DRIVE_PARTS)
            store = HistoryStore(base, "drive", "Google Drive")
            store.ensure()
            readme = base.parent / "README.txt"
            if not readme.exists():
                readme.write_text("HamsterSense stores its private analysis history in the 'history' folder here. Only you can see it unless you share it.\n"
                                  "Delete an analysis inside HamsterSense, or delete this folder, to remove the stored data.\n")
            probe = base / f".write-test-{uuid.uuid4().hex[:6]}"
            probe.write_text("ok")
            probe.unlink()
            store.cleanup_incomplete()
        except HistoryError as ex:
            self.drive, self.drive_error = None, str(ex)
            raise
        except Exception as ex:  # noqa: BLE001
            self.drive, self.drive_error = None, f"{type(ex).__name__}: {ex}"
            raise HistoryError("Google Drive could not be connected (" + self.drive_error + ").") from ex
        self.drive, self.drive_error = store, None
        return store

    @property
    def primary(self) -> HistoryStore:
        return self.drive or self.local

    @property
    def stores(self) -> list[HistoryStore]:
        return [s for s in (self.drive, self.local) if s is not None]

    # -------- reading across stores
    def list_all(self) -> tuple[list[Entry], list[str]]:
        seen, out, bad = set(), [], []
        for st in self.stores:  # Drive first, so a copy that exists in both is shown once, as the durable one
            try:
                es, b = st.list()
            except OSError as ex:  # a dropped Drive mount must not hide the local entries
                bad.append(f"{st.label}: {ex}")
                continue
            bad += b
            for e in es:
                fin = e.data.get("finished_utc")
                if e.id in seen or (fin and ("run", fin) in seen):  # the same finished analysis kept in two stores is listed once, as the durable copy
                    continue
                seen.add(e.id)
                if fin:
                    seen.add(("run", fin))
                out.append(e)
        out.sort(key=lambda e: e.created, reverse=True)
        return out, bad

    def get(self, entry_id: str) -> Entry:
        last: Exception | None = None
        for st in self.stores:
            try:
                return st.get(entry_id)
            except (HistoryError, OSError) as ex:
                last = ex
        raise HistoryError(str(last) if last else "That history entry does not exist.")

    def find_by_sha(self, sha: str | None) -> list[Entry]:
        if not sha:
            return []
        es, _ = self.list_all()
        return [e for e in es if e.sha == sha and not e.data.get("demo")]

    def known_runs(self) -> set[str]:
        """Finish times of the runs already in the history (a run restored from an entry keeps its original finish time, so it is never imported twice)."""
        es, _ = self.list_all()
        return {e.data.get("finished_utc") for e in es if e.data.get("finished_utc")}

    # -------- writing
    def save(self, work: Path, extra: dict | None = None) -> dict:
        """Save a finished analysis to the primary store. If Drive fails, keep it in the session store and say so: results are never dropped."""
        errors = []
        for st in ([self.primary] + ([self.local] if self.primary is not self.local else [])):
            try:
                entry = st.add(work, extra)
                return {"entry": entry, "store": st.kind, "fell_back": st is not self.primary, "error": errors[0] if errors else None}
            except Exception as ex:  # noqa: BLE001
                errors.append(f"{st.label}: {type(ex).__name__}: {ex}")
        raise HistoryError("The analysis could not be saved to the history (" + "; ".join(errors) + ").")

    def delete(self, entry_id: str) -> int:
        """Delete the entry from every store that holds it. Returns how many copies were removed."""
        n = 0
        for st in self.stores:
            try:
                st.get(entry_id)
            except (HistoryError, OSError):
                continue
            st.delete(entry_id)
            n += 1
        if n == 0:
            raise HistoryError("That history entry does not exist.")
        return n

    def local_only(self) -> list[Entry]:
        """Entries that exist only in the session store (what a Drive connection would add durability to)."""
        if self.drive is None:
            return []
        drive_ids = {e.id for e in self.drive.list()[0]}
        return [e for e in self.local.list()[0] if e.id not in drive_ids]

    def copy_local_to_drive(self) -> dict:
        if self.drive is None:
            raise HistoryError("Google Drive is not connected.")
        ok, failed = 0, []
        for e in self.local_only():
            try:
                self.drive.copy_entry_from(self.local, e)
                ok += 1
            except Exception as ex:  # noqa: BLE001
                failed.append(f"{e.id}: {ex}")
        return {"copied": ok, "failed": failed}

    def recover_runs(self, root: Path) -> list[Entry]:
        """Import finished runs found in the session work folder that were never saved to the history (for example the browser was closed
        right after inference). Each is stored once, marked as recovered. Incomplete runs are ignored."""
        root = Path(root)
        work_root = root / "work"
        out: list[Entry] = []
        if not work_root.is_dir():
            return out
        known = self.known_runs()
        for w in sorted(work_root.iterdir()):
            if not w.is_dir():
                continue
            try:
                info = describe_run(w)
            except HistoryError:
                continue
            if info["demo"] or info["source_run"]["finished_utc"] in known:
                continue
            try:
                out.append(self.save(w, {"recovered": True})["entry"])
            except HistoryError:
                continue
        return out

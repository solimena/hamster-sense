"""Animal profile and manual diary, stored privately and persistently.

Layout (one folder per animal): ``<base>/<animal_id>/profile.json`` and ``diary.json``. Everything is plain JSON written atomically
(``.incoming-*`` + ``os.replace``). The base is the session-local folder, or ``MyDrive/HamsterSense/animals`` after the person has authorised
Google Drive (the same opt-in as the analysis history). Nothing is uploaded anywhere; there is no shared database and no telemetry.

Owner-entered values are labelled ``owner_reported`` everywhere they are shown. Nothing here is produced by a model.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from datetime import date, datetime, timezone
from pathlib import Path

SCHEMA_PROFILE = "hamstersense.animal_profile/1"
SCHEMA_DIARY = "hamstersense.diary/1"
SPECIES = ("syrian", "roborovski", "campbell", "winter_white", "chinese", "other")
SEXES = ("female", "male", "unknown")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class AnimalError(Exception):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".incoming-{uuid.uuid4().hex[:8]}-{path.name}"
    tmp.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _read(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _iso_date(v: str | date | None) -> str | None:
    if v in (None, ""):
        return None
    if isinstance(v, date):
        return v.isoformat()
    try:
        return date.fromisoformat(str(v)[:10]).isoformat()
    except ValueError as ex:
        raise AnimalError(f"Not a valid date: {v!r} (use YYYY-MM-DD).") from ex


def _positive(v, what: str) -> float | None:
    if v in (None, "", 0, 0.0):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError) as ex:
        raise AnimalError(f"{what} must be a number.") from ex
    if not (0 < f < 2000):
        raise AnimalError(f"{what} is out of range.")
    return f


def make_profile(name: str, species: str = "other", sex: str = "unknown", birth_date: str | None = None, weight_g: float | None = None,
                 notes: str = "", animal_id: str | None = None) -> dict:
    name = (name or "").strip()
    if not name:
        raise AnimalError("Please give the animal a name.")
    if species not in SPECIES:
        raise AnimalError(f"Unknown species {species!r}.")
    if sex not in SEXES:
        raise AnimalError(f"Unknown sex {sex!r}.")
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:24] or "animal"
    aid = animal_id or f"{slug}-{uuid.uuid4().hex[:6]}"
    if not _ID.match(aid):
        raise AnimalError("Invalid animal id.")
    return {"schema": SCHEMA_PROFILE, "id": aid, "name": name[:60], "species": species, "sex": sex, "birth_date": _iso_date(birth_date),
            "weight_g": _positive(weight_g, "Weight"), "notes": notes[:500], "source": "owner_reported", "created": _now(), "updated": _now()}


def age_text(profile: dict, today: date | None = None) -> str | None:
    """Approximate age from the owner-entered birth date (an estimate when the owner only knows it roughly)."""
    b = profile.get("birth_date")
    if not b:
        return None
    t = today or date.today()
    d = (t - date.fromisoformat(b)).days
    if d < 0:
        return None
    months = d // 30
    return f"{months // 12} y {months % 12} m" if months >= 12 else f"{months} m" if months else f"{d} d"


def empty_diary() -> dict:
    return {"schema": SCHEMA_DIARY, "weights": [], "checkins": [], "notes": []}


class AnimalStore:
    def __init__(self, base: Path | str, label: str = "this session"):
        self.base, self.label = Path(base), label

    def _dir(self, animal_id: str) -> Path:
        if not _ID.match(animal_id or ""):
            raise AnimalError("Invalid animal id.")
        return self.base / animal_id

    def ensure(self) -> None:
        self.base.mkdir(parents=True, exist_ok=True)

    def list(self) -> list[dict]:
        out = []
        if self.base.is_dir():
            for d in sorted(self.base.iterdir()):
                p = _read(d / "profile.json") if d.is_dir() and not d.name.startswith(".") else None
                if p and p.get("schema", "").startswith("hamstersense.animal_profile/"):
                    out.append(p)
        return out

    def save_profile(self, profile: dict) -> dict:
        profile = {**profile, "updated": _now()}
        _atomic_write(self._dir(profile["id"]) / "profile.json", profile)
        return profile

    def profile(self, animal_id: str) -> dict:
        p = _read(self._dir(animal_id) / "profile.json")
        if not p:
            raise AnimalError("This animal profile was not found.")
        return p

    def diary(self, animal_id: str) -> dict:
        d = _read(self._dir(animal_id) / "diary.json")
        if not d:
            return empty_diary()
        for k in ("weights", "checkins", "notes"):
            d.setdefault(k, [])
        return d

    def _save_diary(self, animal_id: str, diary: dict) -> None:
        _atomic_write(self._dir(animal_id) / "diary.json", diary)

    def add_weight(self, animal_id: str, grams, on: str | date | None = None) -> dict:
        g = _positive(grams, "Weight")
        if g is None:
            raise AnimalError("Please enter the weight in grams.")
        d = self.diary(animal_id)
        e = {"id": uuid.uuid4().hex[:8], "date": _iso_date(on) or date.today().isoformat(), "grams": g, "source": "owner_reported"}
        d["weights"].append(e)
        d["weights"].sort(key=lambda x: (x["date"], x["id"]))
        self._save_diary(animal_id, d)
        return e

    def add_checkin(self, animal_id: str, signs: list[str], checked_domains: list[str], note: str = "", on: str | date | None = None) -> dict:
        from .health.domains import DOMAINS
        from .health.knowledge import SIGN_BY_ID
        bad = [s for s in signs if s not in SIGN_BY_ID] + [x for x in checked_domains if x not in DOMAINS]
        if bad:
            raise AnimalError(f"Unknown check-in items: {bad}")
        d = self.diary(animal_id)
        e = {"id": uuid.uuid4().hex[:8], "date": _iso_date(on) or date.today().isoformat(), "signs": sorted(set(signs)),
             "checked_domains": sorted(set(checked_domains)), "note": note[:500], "source": "owner_reported"}
        d["checkins"].append(e)
        d["checkins"].sort(key=lambda x: (x["date"], x["id"]))
        self._save_diary(animal_id, d)
        return e

    def add_note(self, animal_id: str, text: str, on: str | date | None = None) -> dict:
        text = (text or "").strip()
        if not text:
            raise AnimalError("The note is empty.")
        d = self.diary(animal_id)
        e = {"id": uuid.uuid4().hex[:8], "date": _iso_date(on) or date.today().isoformat(), "text": text[:1000], "source": "owner_reported"}
        d["notes"].append(e)
        d["notes"].sort(key=lambda x: (x["date"], x["id"]))
        self._save_diary(animal_id, d)
        return e

    def delete_entry(self, animal_id: str, kind: str, entry_id: str) -> bool:
        if kind not in ("weights", "checkins", "notes"):
            raise AnimalError("Unknown diary section.")
        d = self.diary(animal_id)
        n = len(d[kind])
        d[kind] = [x for x in d[kind] if x["id"] != entry_id]
        if len(d[kind]) != n:
            self._save_diary(animal_id, d)
        return len(d[kind]) != n

    def delete_animal(self, animal_id: str) -> None:
        import shutil
        shutil.rmtree(self._dir(animal_id), ignore_errors=True)

    def export(self, animal_id: str) -> dict:
        return {"profile": self.profile(animal_id), "diary": self.diary(animal_id)}

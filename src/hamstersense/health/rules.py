"""Traffic-light evaluation. Pure functions over owner-reported data and automated observations; no model, no confidence value, no network.

Semantics (fixed by the product requirements):
GREEN  no anomaly observed within the scope of sufficiently reliable observations
YELLOW credible observation requiring attention
RED    warning signs requiring veterinary attention
GREY   insufficient, unavailable, unsupported or unvalidated information

Consequences implemented here:
* An AUTOMATED observation can never be anything but GREY (``automated_observation``): there is no validated automated indicator yet, and a model
  confidence is never read as a health value. It is listed as an unvalidated indicator and does not influence any light.
* A domain is GREEN only when the owner checked it within ``CHECKIN_FRESH_DAYS`` and reported no sign for it (weight: enough measurements and no drop).
* The overall light is the worst known domain light (RED > YELLOW > GREEN); GREEN overall also requires ``MIN_DOMAINS_FOR_GREEN`` domains with
  a GREEN light, otherwise GREY. This is a product parameter, not clinical evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from statistics import median

from . import knowledge as K
from .domains import DOMAINS, Light, Source

CHECKIN_FRESH_DAYS = 7  # product parameter
MIN_DOMAINS_FOR_GREEN = 5  # product parameter, deliberately conservative; needs review
_ORDER = {Light.GREY: 0, Light.GREEN: 1, Light.YELLOW: 2, Light.RED: 3}


@dataclass
class Observation:
    domain: str
    light: Light
    source: Source
    text: str
    sign_id: str | None = None
    date: str | None = None
    sources: tuple[str, ...] = ()


@dataclass
class DomainState:
    domain: str
    light: Light = Light.GREY
    reason: str = "no_data"  # no_data | stale | no_sign_reported | signs_reported | weight_drop | weight_too_few | weight_ok
    observations: list[Observation] = field(default_factory=list)
    automated: list[Observation] = field(default_factory=list)  # unvalidated automated indicators: shown, never counted
    last_checked: str | None = None


def automated_observation(domain: str, text: str, date_: str | None = None) -> Observation:
    """The only way the application creates an automated observation: always GREY, labelled automated, never validated."""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    return Observation(domain, Light.GREY, Source.AUTOMATED, text, date=date_)


def worst(lights) -> Light:
    ls = list(lights)
    return max(ls, key=_ORDER.__getitem__) if ls else Light.GREY


def weight_state(weights: list[dict], today: date) -> tuple[Light, str, dict]:
    """Personal baseline = median of earlier measurements in the last WEIGHT_BASELINE_DAYS days; latest measurement compared with it."""
    pts = sorted(((date.fromisoformat(w["date"]), float(w["grams"])) for w in weights if w.get("date") <= today.isoformat()))
    info: dict = {"n": len(pts), "latest": None, "baseline": None, "change_pct": None}
    if not pts:
        return Light.GREY, "no_data", info
    latest_d, latest = pts[-1]
    info["latest"] = {"date": latest_d.isoformat(), "grams": latest}
    base = [g for d, g in pts[:-1] if (latest_d - d).days <= K.WEIGHT_BASELINE_DAYS]
    if len(base) < K.WEIGHT_MIN_POINTS:
        return Light.GREY, "weight_too_few", info
    b = median(base)
    info["baseline"] = b
    ch = (latest - b) / b
    info["change_pct"] = round(100 * ch, 1)
    if (today - latest_d).days > 3 * CHECKIN_FRESH_DAYS:
        return Light.GREY, "stale", info
    if ch <= -K.WEIGHT_RED_DROP:
        return Light.RED, "weight_drop", info
    if ch <= -K.WEIGHT_YELLOW_DROP:
        return Light.YELLOW, "weight_drop", info
    return Light.GREEN, "weight_ok", info


def evaluate(diary: dict, today: date | None = None, automated: list[Observation] | None = None, lang: str = "en") -> dict:
    """Light per domain + overall, from the owner's diary only. ``automated`` observations are attached but never change a light."""
    today = today or date.today()
    states = {d: DomainState(d) for d in DOMAINS}
    fresh_from = today - timedelta(days=CHECKIN_FRESH_DAYS)
    for ci in diary.get("checkins", []):
        cd = date.fromisoformat(ci["date"])
        if cd > today:
            continue
        for sid in ci.get("signs", []):
            s = K.SIGN_BY_ID.get(sid)
            if s is None or cd < fresh_from:
                continue  # an old sign is history, not a current warning (the diary still shows it)
            st = states[s.domain]
            st.observations.append(Observation(s.domain, s.light, Source.OWNER, getattr(s, lang, s.en), sid, ci["date"], s.sources))
            st.last_checked = max(st.last_checked or "", ci["date"])
        for dom in ci.get("checked_domains", []):
            if dom in states and cd >= fresh_from:
                states[dom].last_checked = max(states[dom].last_checked or "", ci["date"])
    for dom, st in states.items():
        if dom == "weight":
            continue
        if st.observations:
            st.light, st.reason = worst(o.light for o in st.observations), "signs_reported"
        elif st.last_checked:
            st.light, st.reason = Light.GREEN, "no_sign_reported"
        else:
            st.reason = "stale" if any(dom in c.get("checked_domains", []) for c in diary.get("checkins", [])) else "no_data"
    wl, wr, winfo = weight_state(diary.get("weights", []), today)
    w = states["weight"]
    w.light, w.reason = wl, wr
    w.last_checked = winfo["latest"]["date"] if winfo["latest"] else None
    if wl in (Light.YELLOW, Light.RED):
        w.observations.append(Observation("weight", wl, Source.OWNER, f"{winfo['change_pct']:+.1f} % vs personal baseline {winfo['baseline']:.1f} g",
                                          None, winfo["latest"]["date"], ("msd_routine", "woodgreen")))
    for a in automated or []:
        if a.domain in states:
            states[a.domain].automated.append(Observation(a.domain, Light.GREY, Source.AUTOMATED, a.text, a.sign_id, a.date, a.sources))  # forced GREY
    known = [s.light for s in states.values() if s.light != Light.GREY]
    greens = sum(1 for s in states.values() if s.light == Light.GREEN)
    overall = worst(known)
    if overall == Light.GREEN and greens < MIN_DOMAINS_FOR_GREEN:
        overall = Light.GREY
    return {"overall": overall, "domains": states, "known": len(known), "total": len(DOMAINS), "greens": greens, "weight": winfo,
            "min_domains_for_green": MIN_DOMAINS_FOR_GREEN, "today": today.isoformat()}


def key_observations(result: dict, lang: str = "en", limit: int = 3) -> list[dict]:
    """The three most important lines for the dashboard: RED first, then YELLOW, then what to do to fill the grey domains. Texts come from the
    knowledge base, never from a model."""
    from .domains import domain_name
    items: list[dict] = []
    for light in (Light.RED, Light.YELLOW):
        for dom, st in result["domains"].items():
            for o in st.observations:
                if o.light == light:
                    items.append({"light": light, "domain": dom, "title": domain_name(dom, lang), "text": o.text, "source": Source.OWNER, "date": o.date,
                                  "action": K.VET_ADVICE[light][lang if lang in ("en", "it") else "en"]})
    if not items:
        unknown = [d for d, s in result["domains"].items() if s.light == Light.GREY]
        if result["known"] == 0:
            items.append({"light": Light.GREY, "domain": None, "title": "", "text": "", "source": Source.OWNER, "date": None, "action": "checkin"})
        else:
            items.append({"light": result["overall"], "domain": None, "title": "", "text": "", "source": Source.OWNER, "date": None, "action": "no_sign"})
        if unknown:
            items.append({"light": Light.GREY, "domain": None, "title": "", "text": ",".join(unknown), "source": Source.OWNER, "date": None, "action": "grey_domains"})
    return items[:limit]

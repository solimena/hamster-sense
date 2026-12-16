"""Pure HTML builders of the consumer home dashboard (no widgets, no model). Every light is shown as colour + symbol + words, never colour alone."""
from __future__ import annotations

import base64

from hamstersense import animals as A
from hamstersense.health import knowledge as K
from hamstersense.health import rules as R
from hamstersense.health.domains import DOMAINS, Light, Source, domain_name
from hamstersense.i18n import e, tr
from hamstersense.ui_theme import icon

SYMBOL = {Light.GREEN: "check", Light.YELLOW: "alert", Light.RED: "alert", Light.GREY: "info"}
SRC_KEY = {Source.OWNER: "c_src_owner", Source.AUTOMATED: "c_src_auto", Source.VALIDATED: "c_src_val"}


def light_label(lang: str, light: Light) -> str:
    return tr(lang, f"c_L_{light.value}")


def light_chip(lang: str, light: Light, big: bool = False) -> str:
    return (f'<span class="hs-light hs-l-{light.value}{" big" if big else ""}">{icon(SYMBOL[light], 22 if big else 16)}'
            f'<span class="hs-lt">{e(light_label(lang, light))}</span></span>')


def photo_html(jpeg: bytes | None, alt: str) -> str:
    if not jpeg:
        return f'<div class="hs-photo empty">{icon("paw", 40)}</div>'
    return f'<div class="hs-photo"><img alt="{e(alt)}" src="data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}"></div>'


def profile_html(lang: str, profile: dict, jpeg: bytes | None, weight_info: dict, today=None) -> str:
    bits = [tr(lang, f"c_sp_{profile['species']}"), tr(lang, f"c_sx_{profile['sex']}")]
    age = A.age_text(profile, today)
    if age:
        bits.append(tr(lang, "c_age", a=age))
    last = weight_info.get("latest")
    if last:
        bits.append(tr(lang, "c_weight_last", g=last["grams"], d=last["date"]))
    elif profile.get("weight_g"):
        bits.append(f"{profile['weight_g']:.0f} g")
    return (f'<div class="hs-profile">{photo_html(jpeg, profile["name"])}<div class="hs-pinfo"><div class="hs-h1">{e(profile["name"])}</div>'
            f'<div class="hs-sub">{e(" · ".join(bits))}</div><div class="hs-small">{e(tr(lang, "c_owner_entered"))}</div></div></div>')


def overall_html(lang: str, res: dict) -> str:
    return (f'<div class="hs-overall hs-l-{res["overall"].value}"><div class="hs-small">{e(tr(lang, "c_overall"))}</div>{light_chip(lang, res["overall"], True)}'
            f'<div class="hs-sub">{e(tr(lang, f"c_L_{res["overall"].value}_d"))}</div>'
            f'<div class="hs-small">{e(tr(lang, "c_basis", k=res["known"], n=res["total"]))}</div></div>')


def domains_html(lang: str, res: dict) -> str:
    rows = []
    for d in DOMAINS:
        st = res["domains"][d]
        auto = f'<span class="hs-tag">{e(tr(lang, "c_src_auto"))}</span>' if st.automated else ""
        src = f'<span class="hs-tag">{e(tr(lang, "c_src_owner"))}</span>' if st.light != Light.GREY else ""
        rows.append(f'<div class="hs-dom"><span class="hs-dn">{e(domain_name(d, lang))}</span>{light_chip(lang, st.light)}{src}{auto}</div>')
    return f'<div class="hs-h2">{e(tr(lang, "c_areas"))}</div><div class="hs-doms">{"".join(rows)}</div>'


def key_html(lang: str, res: dict) -> str:
    items = R.key_observations(res, lang)
    out = []
    for it in items:
        if it["action"] == "checkin":
            title, body, light = tr(lang, "c_key_none_t"), tr(lang, "c_key_none_b"), Light.GREY
        elif it["action"] == "no_sign":
            title, body, light = tr(lang, "c_key_ok_t"), tr(lang, "c_key_ok_b"), it["light"]
        elif it["action"] == "grey_domains":
            n = len([x for x in it["text"].split(",") if x])
            title, body, light = tr(lang, "c_key_grey_t"), tr(lang, "c_key_grey_b", n=n), Light.GREY
        else:
            title, body, light = it["title"], f'{it["text"]}. {it["action"]}', it["light"]
        out.append(f'<div class="hs-key hs-l-{light.value}">{light_chip(lang, light)}<div class="hs-kt">{e(title)}</div><div class="hs-kb">{e(body)}</div></div>')
    return f'<div class="hs-h2">{e(tr(lang, "c_key"))}</div>' + "".join(out)


def trend_svg(weights: list[dict], info: dict, w: int = 320, h: int = 110) -> str:
    pts = [(x["date"], x["grams"]) for x in weights][-30:]
    if len(pts) < 2:
        return ""
    gs = [g for _d, g in pts] + ([info["baseline"]] if info.get("baseline") else [])
    lo, hi = min(gs), max(gs)
    span = (hi - lo) or 1.0
    xy = [(10 + i * (w - 20) / (len(pts) - 1), h - 12 - (g - lo) / span * (h - 24)) for i, (_d, g) in enumerate(pts)]
    path = " ".join(f"{x:.1f},{y:.1f}" for x, y in xy)
    base = ""
    if info.get("baseline"):
        by = h - 12 - (info["baseline"] - lo) / span * (h - 24)
        base = f'<line x1="10" x2="{w - 10}" y1="{by:.1f}" y2="{by:.1f}" stroke="#7A8480" stroke-dasharray="4 4"/>'
    dots = "".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3" fill="#426B50"/>' for x, y in xy)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="weight trend">{base}<polyline fill="none" stroke="#426B50" stroke-width="2" points="{path}"/>{dots}</svg>')


def trend_html(lang: str, diary: dict, res: dict) -> str:
    info = res["weight"]
    if info["baseline"] is None:
        head = f'<div class="hs-sub">{e(tr(lang, "c_trend_none"))}</div>'
    else:
        head = f'<div class="hs-sub">{e(tr(lang, "c_trend_line", g=info["latest"]["grams"], b=info["baseline"], c=info["change_pct"]))}</div>'
    return head + trend_svg(diary.get("weights", []), info) + f'<div class="hs-small">{e(tr(lang, "c_trend_note"))}</div>'


def vet_html(lang: str, res: dict) -> str:
    cites = "".join(f'<li><a href="{e(s["url"])}" target="_blank" rel="noopener">{e(s["title"])}</a></li>' for s in K.SOURCES.values())
    general = "".join(f"<li>{e(t)}</li>" for t in K.GENERAL_GUIDANCE[lang if lang in K.GENERAL_GUIDANCE else "en"])
    overall = res["overall"]
    return (f'<div class="hs-banner bad">{icon("alert", 20)}<div>{e(tr(lang, "c_vet_emerg"))}</div></div>'
            f'<div class="hs-sub">{e(K.VET_ADVICE[overall][lang if lang in ("en", "it") else "en"])}</div><ul>{general}</ul>'
            f'<div class="hs-small">{e(tr(lang, "c_vet_unreviewed"))}</div><div class="hs-h3">{e(tr(lang, "c_sources"))} ({e(tr(lang, "c_retrieved", d=K.RETRIEVED))})</div><ul>{cites}</ul>')


def film_html(lang: str) -> str:
    return "<ul>" + "".join(f"<li>{e(tr(lang, f'c_film_{i}'))}</li>" for i in range(1, 6)) + "</ul>"


def about_html(lang: str) -> str:
    return "".join(f'<p class="hs-small">{e(tr(lang, k) if k != "c_about_3" else tr(lang, k, k=R.MIN_DOMAINS_FOR_GREEN, d=R.CHECKIN_FRESH_DAYS))}</p>'
                   for k in ("c_about_1", "c_about_2", "c_about_3"))


def auto_html(lang: str, photo_meta: dict | None) -> str:
    body = tr(lang, "c_auto_none") if not photo_meta or photo_meta.get("frames_with_any") is None else tr(lang, "c_auto_line", a=photo_meta["frames_with_any"], n=photo_meta["frames"])
    return f'<div class="hs-h3">{e(tr(lang, "c_auto_title"))}</div><div class="hs-small">{e(body)}</div>'


def diary_entry_text(lang: str, kind: str, x: dict) -> str:
    if kind == "weights":
        return tr(lang, "c_di_w", g=x["grams"])
    if kind == "notes":
        return x["text"]
    if x["signs"]:
        names = ", ".join(K.SIGN_BY_ID[s].en if lang != "it" else K.SIGN_BY_ID[s].it for s in x["signs"] if s in K.SIGN_BY_ID)
        return tr(lang, "c_di_c_signs", s=names) + (f" — {x['note']}" if x.get("note") else "")
    return tr(lang, "c_di_c_none", n=len(x["checked_domains"])) + (f" — {x['note']}" if x.get("note") else "")

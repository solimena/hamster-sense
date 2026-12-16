"""Lightweight, bilingual HTML for the app's Results screen and in-app report: no Plotly, no ipywidgets, no scrolling containers.

Everything is built from the files of a finished run (``data.RunData``), only reads them, and returns HTML strings, so it can be retried at will.
Charts are small inline SVG (a few KB) that scale with their container. Nothing here filters or rewrites raw predictions, and nothing interprets
health, pain, activity or behaviour. The four measures are always shown separately and never merged into one number.
"""

from __future__ import annotations

import base64

from pathlib import Path

from hamstersense.dashboard import data as D
from hamstersense.dashboard import html as H
from hamstersense.i18n import e, tr
from hamstersense.ui_theme import banner, icon, kv, tile

SERIES_COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]  # colour-blind-safe, readable on white
MAX_REVIEW_IMAGES = 6


def pct(a: float | None, n: float | None = None) -> str:
    if n is not None:
        a = (a / n) if n else None
    return "n/a" if a is None else f"{100 * a:.0f}%"


def headline_key(run: D.RunData) -> str:
    return {"accepted_keypoints_present": "rs_cap_supported", "detections_present_view_unsupported": "rs_cap_unsupported",
            "detections_present_none_accepted": "rs_cap_noaccept", "zero_detections": "rs_cap_zero"}[D.overview(run)["detection_summary"]["outcome"]]


def headline(run: D.RunData, lang: str) -> str:
    m = D.measures(run)
    return tr(lang, headline_key(run), r=m["raw"]["frames_with_any"], n=m["frames"], v=m["accepted"]["frames_with_any"], thr=f"{m['threshold']:.2f}")


def tiles_html(run: D.RunData, lang: str) -> str:
    """The four measures as four separate tiles, never combined."""
    m = D.measures(run)
    n, thr = m["frames"], f"{m['threshold']:.2f}"
    sup = m["view"]["supported"]
    return ('<div class="hs-tiles">' +
            tile("target", tr(lang, "t_raw"), pct(m["raw"]["frames_with_any"], n), tr(lang, "t_raw_sub")) +
            tile("sliders", tr(lang, "t_thr", thr=thr), pct(m["threshold_coverage"]["frames_with_any"], n), tr(lang, "t_thr_sub" if sup else "t_thr_sub_exp")) +
            tile("eye", tr(lang, "t_view"), tr(lang, "t_view_yes" if sup else "t_view_no"), tr(lang, "t_view_sub", v=tr(lang, {"top_down_fixed": "view_top_down_fixed", "side_fixed": "view_side_fixed",
                 "handheld": "view_handheld", "unknown": "view_unknown"}.get(str(m["view"]["declared"]), "view_unknown"))), "" if sup else "warn") +
            tile("flask", tr(lang, "t_acc"), tr(lang, "t_acc_val"), tr(lang, "t_acc_sub"), "mute", small=True) + "</div>")


def summary_html(run: D.RunData, lang: str, demo: bool, converted: bool, timing_note: str | None) -> str:
    sup = run.view_supported
    parts = [f'<div class="hs-h1">{e(tr(lang, "rs_ready"))}</div>']
    if demo:
        parts.append(f'<div class="hs-demo" style="margin-top:8px">{e(tr(lang, "demo_banner"))}</div>')
    parts.append(f'<div class="hs-sub">{e(headline(run, lang))}</div>')
    extra = []
    if not sup:
        extra.append(banner("warn", f"<b>{e(tr(lang, 'rs_exploratory'))}</b>"))
    if converted:
        extra.append(banner("info", e(tr(lang, "rs_converted"))))
    out = "".join(parts)
    if extra:
        out += '<div class="hs-stack" style="margin-top:10px">' + "".join(extra) + "</div>"
    return out


def not_accuracy_html(lang: str, timing_note: str | None) -> str:
    t = f'<div class="hs-small" style="margin-top:6px">{e(timing_note)}</div>' if timing_note else ""
    return f'<div class="hs-tag">{icon("shield", 16)}<span>{e(tr(lang, "rs_not_accuracy"))}</span></div>{t}'


def _best_rows(run: D.RunData, bf: dict) -> list[dict]:
    return [r for r in run.pose if r["frame_index"] == bf["frame_index"]]


def frame_card_html(run: D.RunData, lang: str) -> str:
    """The representative photograph of the animal: the CLEAN frame, automatically zoomed on the animal, with no landmark labels and no technical
    caption on the picture. The landmark overlay is in the expert section (``overlay_card_html``). Raises nothing for a missing frame: says so."""
    import cv2

    from hamstersense.report.zoom import zoom_to_animal
    bf = D.best_frame(run)
    head = f'<div class="hs-h2" style="margin-bottom:8px">{e(tr(lang, "rs_frame_title"))}</div>'
    if bf is None or (bf["raw"] is None and bf["overlay"] is None):
        return head + banner("info", e(tr(lang, "rs_frame_none")))
    img = cv2.imread(str(bf["raw"])) if bf["raw"] is not None else None
    if img is None:  # no clean frame stored: fall back to the overlay picture rather than showing nothing
        b = H._thumb_b64(bf["overlay"], 960)
        return head + f'<div class="hs-media"><img alt="{e(tr(lang, "rs_frame_title"))}" src="data:image/jpeg;base64,{b}"></div>'
    crop, _info = zoom_to_animal(img, _best_rows(run, bf))
    ok, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 88])
    b = base64.b64encode(buf.tobytes()).decode() if ok else H._thumb_b64(bf["raw"], 960)
    t = run.timestamps[bf["frame_index"]] if bf["frame_index"] < len(run.timestamps) else None
    cap = tr(lang, "rs_frame_plain", t=(f"{t:.1f} s" if t is not None else f"#{bf['frame_index']}"))
    return head + f'<div class="hs-media"><img alt="{e(tr(lang, "rs_frame_title"))}" src="data:image/jpeg;base64,{b}"></div><div class="hs-cap">{e(cap)}</div>'


def overlay_card_html(run: D.RunData, lang: str) -> str:
    """EXPERT section: the unzoomed frame with the raw landmark markers (no names, no caption on the picture; legend and counts below it)."""
    import cv2

    from hamstersense.report.overlay import draw_overlay
    bf = D.best_frame(run)
    if bf is None or bf["raw"] is None:
        return banner("info", e(tr(lang, "rs_frame_none")))
    img = cv2.imread(str(bf["raw"]))
    if img is None:
        return banner("info", e(tr(lang, "rs_frame_failed")))
    ov = draw_overlay(img, _best_rows(run, bf), "", run.pipeline_threshold, names=False)
    ok, buf = cv2.imencode(".jpg", ov, [cv2.IMWRITE_JPEG_QUALITY, 85])
    b = base64.b64encode(buf.tobytes()).decode()
    cap = tr(lang, "rs_frame_caption", i=bf["frame_index"], t="", n=bf["raw_keypoints"], h=bf["raw_keypoints_at_or_above_threshold"])
    return (f'<div class="hs-media"><img alt="overlay" src="data:image/jpeg;base64,{b}"></div><div class="hs-cap">{e(cap)}</div>'
            f'<div class="hs-cap">{e(tr(lang, "rs_frame_legend"))}</div>')


def coverage_bars_html(run: D.RunData, lang: str) -> str:
    rows = []
    for r in D.coverage_table(run):
        a, b = r["raw_coverage"] or 0, r["threshold_coverage"] or 0
        rows.append(f'<div class="row"><div class="nm">{e(r["landmark"])}</div><div class="tr"><div class="b2" style="width:{100 * a:.1f}%"></div>'
                    f'<div class="b1" style="width:{100 * b:.1f}%"></div></div><div class="vals">{pct(a)} · {pct(b)}</div></div>')
    # NB: wide bar (light) = raw coverage, narrow dark bar = at/above threshold, both over the same track
    return (f'<div class="hs-h3">{e(tr(lang, "chart_cov"))}</div><div class="hs-small">{e(tr(lang, "chart_cov_note"))}</div>'
            f'<div class="hs-legend"><span><i style="background:#9DBBA6"></i>{e(tr(lang, "t_raw"))}</span><span><i style="background:#426B50"></i>{e(tr(lang, "t_thr", thr=f"{run.pipeline_threshold:.2f}"))}</span></div>'
            f'<div class="hs-bars">{"".join(rows)}</div>')


def confidence_svg(run: D.RunData, lang: str, max_series: int = 4) -> str:
    """Raw confidence over time for the default landmarks. Gaps (no value) break the line: unknown is not zero."""
    lms = D.default_landmarks(run)[:max_series]
    series = [(lm, D.confidence_series(run, lm)) for lm in lms]
    ts = [t for _, s in series for t in s["t"] if t is not None]
    if not ts:
        return f'<div class="hs-small">{e(tr(lang, "chart_none"))}</div>'
    W, Hh, L, R, T, B = 320.0, 190.0, 34.0, 8.0, 8.0, 30.0
    t0, t1 = min(ts), max(ts)
    span = (t1 - t0) or 1.0
    X = lambda t: L + (t - t0) / span * (W - L - R)  # noqa: E731
    Y = lambda c: T + (1 - c) * (Hh - T - B)  # noqa: E731
    g = []
    for v in (0, 0.5, 1):
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(v):.1f}" y2="{Y(v):.1f}" stroke="#DCE3DA" stroke-width="1"/>'
                 f'<text x="{L - 4}" y="{Y(v) + 4:.1f}" text-anchor="end" font-size="10" fill="#52625A">{v:g}</text>')
    th = run.pipeline_threshold
    g.append(f'<line x1="{L}" x2="{W - R}" y1="{Y(th):.1f}" y2="{Y(th):.1f}" stroke="#25332B" stroke-width="1.2" stroke-dasharray="4 3"/>')
    for k in range(5):
        tt = t0 + span * k / 4
        g.append(f'<text x="{X(tt):.1f}" y="{Hh - 14}" text-anchor="middle" font-size="10" fill="#52625A">{tt:.1f}</text>')
    g.append(f'<text x="{(L + W - R) / 2:.1f}" y="{Hh - 2}" text-anchor="middle" font-size="10" fill="#52625A">{e(tr(lang, "chart_seconds"))}</text>')
    for i, (lm, s) in enumerate(series):
        seg, d = [], []
        for t, c in zip(s["t"], s["confidence"]):
            if t is None or c is None:
                if seg:
                    d.append(seg)
                seg = []
            else:
                seg.append((X(t), Y(min(max(c, 0), 1))))
        if seg:
            d.append(seg)
        path = "".join("M" + "L".join(f"{x:.1f},{y:.1f}" for x, y in sg) if len(sg) > 1 else f"M{sg[0][0]:.1f},{sg[0][1]:.1f}h0.1" for sg in d)
        g.append(f'<path d="{path}" fill="none" stroke="{SERIES_COLORS[i % 4]}" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"/>')
    legend = "".join(f'<span><i style="background:{SERIES_COLORS[i % 4]}"></i>{e(lm)}</span>' for i, (lm, _) in enumerate(series))
    return (f'<div class="hs-h3">{e(tr(lang, "chart_conf"))}</div><div class="hs-small">{e(tr(lang, "chart_conf_note"))}</div>'
            f'<svg class="hs-svg" viewBox="0 0 {W:.0f} {Hh:.0f}" role="img" aria-label="{e(tr(lang, "chart_conf"))}">{"".join(g)}</svg><div class="hs-legend">{legend}</div>')


def charts_html(run: D.RunData, lang: str) -> str:
    return confidence_svg(run, lang) + coverage_bars_html(run, lang)


def review_html(run: D.RunData, lang: str) -> str:
    pairs = D.review_frame_pairs(run)
    if not pairs:
        return f'<div class="hs-small">{e(tr(lang, "review_none"))}</div>'
    out = [banner("info", e(tr(lang, "review_note")))]
    for p in pairs[:MAX_REVIEW_IMAGES]:
        if p["overlay"] is None:
            continue
        out.append(f'<div class="hs-h3">{e(tr(lang, "rs_frame_title").split(" ")[0])} {p["frame_index"]}</div><div class="hs-media"><img class="rf" alt="" '
                   f'src="data:image/jpeg;base64,{H._thumb_b64(p["overlay"], 480)}"></div>')
    if len(pairs) > MAX_REVIEW_IMAGES:
        out.append(f'<div class="hs-small">{MAX_REVIEW_IMAGES} / {len(pairs)} · ZIP: analysis/review_frames</div>')
    return "".join(out)


def technical_html(run: D.RunData, lang: str, run_dir: str | Path | None = None, max_log_chars: int = 20000) -> str:
    """Timings, throughput, hardware and the model library's captured log. Shown in English (it is data); no horizontal scrolling."""
    t = D.technical(run)
    out = [f'<div class="hs-small">{e(tr(lang, "tech_note_en"))}</div>']
    tm, tp, hw = t["timings"], t["throughput"], t["hardware"]
    if tm:
        out.append(kv([("frame-quality pass", f"{tm['quality_pass_s']} s"), ("pose inference (incl. model load)", f"{tm['inference_s']} s"), ("annotated video + frames", f"{tm['render_s']} s"),
                       ("total pipeline", f"{tm['total_s']} s")]))
    if tp:
        out.append(kv([("frames analysed", str(tp["frames"])), ("inference frames/s", str(tp["inference_frames_per_s"])), ("inference megapixels/s", str(tp["inference_megapixels_per_s"])),
                       ("end-to-end frames/s", str(tp["end_to_end_frames_per_s"]))]))
    if hw:
        smi = hw.get("nvidia_smi") or {}
        out.append(kv([("device requested", str(hw.get("device_requested"))), ("CUDA available", str(hw.get("cuda_available"))), ("GPU", str(hw.get("cuda_device") or smi.get("name") or "none detected")),
                       ("GPU memory / driver", f"{smi.get('memory', 'n/a')} / {smi.get('driver', 'n/a')}"), ("torch / CUDA", f"{hw.get('torch')} / {hw.get('cuda_version')}"),
                       ("CPU cores / RAM (GB)", f"{hw.get('cpu_count')} / {hw.get('ram_gb')}")]))
    if not (tm or tp or hw):
        out.append('<div class="hs-small">No timings or hardware were recorded for this run.</div>')
    if t["log_text"]:
        txt = t["log_text"]
        shown = txt if len(txt) <= max_log_chars else txt[: max_log_chars // 2] + f"\n... [{len(txt) - max_log_chars} characters not shown; full text in inference_log.txt in the ZIP] ...\n" + txt[-max_log_chars // 2:]
        li = t["inference_log"] or {}
        out.append(f'<div class="hs-h3">Model library output</div><div class="hs-small">warnings captured: {li.get("n_warnings", 0)}</div><pre>{e(shown)}</pre>')
    else:
        out.append('<div class="hs-small">No model-library log was captured for this run.</div>')
    if run_dir:
        out.append(f'<div class="hs-small">{e(tr(lang, "tech_files", path=str(run_dir)))}</div>')
    return "".join(out)


def science_html(run: D.RunData, lang: str) -> str:
    ev = D.evaluation_view(run)
    status = tr(lang, "sci_not_eval") if ev["status"] == "NOT_EVALUATED" else ev["status"]
    lims = "".join(f"<li>{e(tr(lang, f'lim_{i}'))}</li>" for i in range(1, 7))
    return (banner("warn" if ev["status"] == "NOT_EVALUATED" else "info", f"<b>{e(tr(lang, 'sci_status', s=status))}</b><br>{e(tr(lang, 'sci_body'))}", "flask") +
            f'<div class="hs-h3">{e(tr(lang, "rp_limits"))}</div><ul class="hs-list">{lims}</ul>')


def report_html(run: D.RunData, lang: str, demo: bool, frame_card: str | None = None) -> str:
    """A readable report rendered inside the app: summary, the four measures with plain-language meaning, how it was made, charts, limits."""
    o = D.overview(run)
    m = D.measures(run)
    v = o["video"]
    thr = f"{m['threshold']:.2f}"
    n = m["frames"]
    wa = (o["model"].get("details") or {}).get("weights_authorization")
    prov = run.provenance or {}
    out = [f'<div class="hs-h1">{e(tr(lang, "rp_title"))}</div><div class="hs-sub">{e(tr(lang, "rp_intro"))}</div>']
    if demo:
        out.append(f'<div class="hs-demo" style="margin-top:8px">{e(tr(lang, "demo_banner"))}</div>')
    out.append(banner("warn", f"<b>{e(tr(lang, 'badge_research'))}</b><br>{e(tr(lang, 'lim_2'))}", "shield"))
    out.append(f'<div class="hs-sub">{e(headline(run, lang))}</div>')
    if not run.view_supported:
        out.append(banner("warn", f"<b>{e(tr(lang, 'rs_exploratory'))}</b>"))
    out.append(f'<div class="hs-h3">{e(tr(lang, "rp_measures"))}</div>')
    out.append(kv([(f"1 · {tr(lang, 't_raw')}: {pct(m['raw']['frames_with_any'], n)}", tr(lang, "rp_m1")),
                   (f"2 · {tr(lang, 't_thr', thr=thr)}: {pct(m['threshold_coverage']['frames_with_any'], n)}" + (" (exploratory)" if not run.view_supported else ""), tr(lang, "rp_m2", thr=thr)),
                   (f"3 · {tr(lang, 't_view')}: {tr(lang, 't_view_yes' if run.view_supported else 't_view_no')}", tr(lang, "rp_m3")),
                   (f"4 · {tr(lang, 't_acc')}: {tr(lang, 't_acc_val')}", tr(lang, "rp_m4")),
                   (f"{tr(lang, 'rp_valid')}: {tr(lang, 'rp_valid_val', c=m['accepted']['cells'], f=m['accepted']['frames_with_any'])}",
                    tr(lang, "rp_valid_zero_view") if not run.view_supported else tr(lang, "rp_m3"))], strong=True))
    if frame_card:
        out.append(frame_card)
    out.append(f'<div class="hs-h3">{e(tr(lang, "rp_video"))}</div>')
    out.append(kv([(tr(lang, "rp_size"), f"{v['width_px']} × {v['height_px']} px"), (tr(lang, "rp_dur"), f"{v['duration_s']:.1f} s"), (tr(lang, "rp_frames"), str(n)),
                   (tr(lang, "rp_view"), str(m["view"]["declared"])), (tr(lang, "rp_threshold"), thr), ("", tr(lang, "rp_no_calib"))]))
    out.append(charts_html(run, lang))
    out.append(f'<div class="hs-h3">{e(tr(lang, "rp_how"))}</div>')
    out.append(kv([(tr(lang, "rp_model"), str(o["model"]["model_id"])), (tr(lang, "rp_revision"), str(o["model"]["revision"])),
                   (tr(lang, "rp_weights"), str(wa["declared_by_user"]) if wa else "n/a"),
                   (tr(lang, "rp_code"), str(prov.get("commit", "n/a"))), (tr(lang, "rp_source"), str(o["source_sha256"]))]))
    out.append(science_html(run, lang))
    return "".join(out)


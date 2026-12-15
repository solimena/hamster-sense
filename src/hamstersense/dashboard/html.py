"""HTML section builders shared by the notebook dashboard and the static report (escaped, no external resources)."""

from __future__ import annotations

import base64
from html import escape as esc

from hamstersense.dashboard import data as D
from hamstersense.schema import LIMITATIONS

CSS = """
body{font-family:'Inter','Segoe UI',system-ui,sans-serif;color:#2E3B2D;background:#FBF7EC;max-width:1100px;margin:0 auto;padding:12px 18px;line-height:1.45}
h1{font-size:24px;font-weight:650}h2{font-size:18px;border-bottom:1px solid #E2DAC3;padding-bottom:4px;margin-top:28px}h3{font-size:15px}
img,video,canvas,svg{max-width:100%;height:auto}.hs-scroll{overflow-x:auto;max-width:100%;-webkit-overflow-scrolling:touch}
table{border-collapse:separate;border-spacing:0;margin:8px 0;font-size:13px;border:1px solid #E2DAC3;border-radius:12px;overflow:hidden;background:#FFFDF7}
td,th{border-bottom:1px solid #EFE9D6;padding:5px 10px;text-align:left}th{background:#EEF3E8;color:#3E5A3C;font-weight:600}
.num{text-align:right;font-variant-numeric:tabular-nums}
.note{background:#EEF3E8;border-left:4px solid #7C9A7A;border-radius:10px;padding:8px 12px;margin:8px 0;font-size:13px}
.warn{background:#F8EFD3;border-left:4px solid #D1AE55;border-radius:10px;padding:8px 12px;margin:8px 0;font-size:13px}
.bad{background:#F7E3DC;border-left:4px solid #C0654B;border-radius:10px;padding:8px 12px;margin:8px 0;font-size:13px}
.grid{display:flex;gap:10px;flex-wrap:wrap}.grid>div{flex:1 1 280px}
img.rf{max-width:100%;border:1px solid #E2DAC3;border-radius:10px}
code{background:#F1ECDC;padding:0 4px;border-radius:4px}
"""


def _f(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def _pct(v):
    return "n/a" if v is None else f"{100 * v:.1f}%"


def _table(headers, rows, num_cols=()):
    h = "".join(f"<th>{esc(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f'<td class="{"num" if i in num_cols else ""}">{esc(str(c))}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="hs-scroll"><table><tr>{h}</tr>{body}</table></div>'  # wide tables scroll inside their card instead of overflowing a phone screen


def concepts_html() -> str:
    return ('<div class="grid">'
            f'<div class="note"><b>1. Model confidence</b><br>{esc(D.MODEL_CONFIDENCE_NOTE)}</div>'
            f'<div class="note"><b>2. Detection coverage</b><br>{esc(D.COVERAGE_NOTE)}</div>'
            f'<div class="warn"><b>3. Independently measured anatomical accuracy</b><br>{esc(D.ACCURACY_NOTE)}</div></div>')


def overview_html(run: D.RunData) -> str:
    o = D.overview(run)
    v, ds = o["video"], o["detection_summary"]
    wa = o["model"].get("details", {}).get("weights_authorization")
    rows = [
        ("Session", o["session_id"]), ("Source SHA-256", o["source_sha256"]),
        ("Frame size", f"{v['width_px']} x {v['height_px']} px"), ("Frames decoded", v["frame_count_decoded"]),
        ("Nominal fps", _f(v["fps_nominal"], 2)), ("Duration", f"{_f(v['duration_s'], 2)} s"),
        ("Timestamps", v["timing_source"]), ("Rotation metadata", v["orientation_meta_deg"]),
        ("Camera view (declared by user, not inferred)", f"{o['camera_view']['declared']} (supported: {o['camera_view']['supported']})"),
        ("Model", o["model"]["model_id"]), ("Scientific inference", o["model"]["is_scientific_inference"]),
        ("Model revision", o["model"]["revision"]),
        ("Weights authorization (user attestation, unverified)", wa["declared_by_user"] if wa else "n/a (no restricted weights used)"),
        ("Pipeline acceptance threshold", o["pipeline_threshold"]), ("Calibration", "absent: pixel units only"),
        ("Independent sample", "none recorded" if not o["independent_sample"] else
         f"n={o['independent_sample']['n']}, seed={o['independent_sample']['seed']}; excluded from review frames; "
         f"keypoints hidden in annotated video: {o['independent_sample']['keypoints_hidden_in_annotated_video']}"),
        ("HamsterSense / Python", f"{o['software']['hamstersense']} / {o['software']['python']}"),
        ("Processed", f"{o['processing']['started_utc']} to {o['processing']['finished_utc']}"),
    ]
    conv = (run.provenance or {}).get("input_conversion")
    if conv:
        rows.insert(2, ("Input video", f"{conv['original_file_name']} (SHA-256 {conv['original_sha256'][:16]}...), stored {conv['original_stored_size_px'][0]} x {conv['original_stored_size_px'][1]} px, "
                        f"rotation metadata {conv['original_rotation_cw_deg']} deg"))
        rows.insert(3, ("Analysed copy", ("converted: " + conv["transform"] + "; " + "; ".join(conv["reasons"])) if conv["converted"] else conv["transform"]))
        rows.insert(4, ("Coordinates", "pixels of the analysed frame; mapping back to the original file is stored in input_conversion.json"))
    out = ["<h3>Video and processing summary</h3>", _table(["Item", "Value"], rows)]
    out.append("<h3>Detection outcome</h3>")
    kind = {"zero_detections": "bad", "detections_present_none_accepted": "warn"}.get(ds["outcome"], "note")
    headline = {"zero_detections": "ZERO DETECTIONS: the model returned no keypoint in any frame. This is a valid outcome to record, not a success.",
                "detections_present_none_accepted": "Raw detections exist but none reached the pipeline threshold.",
                "accepted_keypoints_present": "Accepted keypoints are present in some frames (see coverage). This describes model output only."}[ds["outcome"]]
    out.append(f'<div class="{kind}"><b>{esc(headline)}</b></div>')
    out.append(_table(["Measure", "Frames"], [
        ("total", ds["frames_total"]), ("with any raw keypoint", ds["frames_with_any_raw_keypoint"]),
        ("with at least one accepted keypoint", ds["frames_with_accepted_keypoint"]),
        ("no detection", ds["frames_no_detection"]), ("not processed", ds["frames_not_processed"]),
        ("accepted keypoints (all landmarks)", ds["accepted_keypoints_total"])], (1,)))
    for w in o["warnings"]:
        out.append(f'<div class="warn">{esc(w)}</div>')
    return "".join(out)


def coverage_html(run: D.RunData) -> str:
    rows = [(r["landmark"], r["frames"], r["accepted"], _pct(r["coverage"]), r["n_low_confidence"], r["n_missing"],
             r["n_invalid_prediction"], r["n_unsupported_view"], r["n_no_detection"], r["n_not_processed"]) for r in D.coverage_table(run)]
    return (f'<div class="note">{esc(D.COVERAGE_NOTE)}</div>' +
            _table(["landmark", "frames", "accepted", "coverage", "low conf.", "missing", "invalid", "unsupported view", "no detection", "not processed"],
                   rows, range(1, 10)))


def observations_html(run: D.RunData) -> str:
    t = D.observation_totals(run)
    rows = [(s, D.STATUS_TEXT[s], t["counts"][s], _pct(t["fractions"][s])) for s in D.STATUS_ORDER]
    return ('<div class="note">Every (frame, landmark) cell has exactly one status. Missing, invalid, low-confidence and unsupported '
            'observations are unknown values, never evidence of inactivity.</div>' +
            _table(["status", "meaning", "cells", "share"], rows, (2, 3)))


def quality_html(run: D.RunData) -> str:
    q = D.quality_stats(run)
    rows = [("blur (variance of Laplacian)", *(_f(q["blur_laplacian_var"][k]) for k in ("min", "median", "max"))),
            ("mean luminance (0-255)", *(_f(q["mean_luminance"][k]) for k in ("min", "median", "max")))]
    chk = [(c, ", ".join(f"{k}: {v}" for k, v in sorted(d.items()))) for c, d in q["frame_checks"].items()]
    th = q["thresholds"]
    return ("<h3>Measured frame-quality statistics</h3>" + _table(["measure", "min", "median", "max"], rows, (1, 2, 3)) +
            f'<div class="note">Thresholds are experimental and uncalibrated ({esc(str(th))}).</div>' +
            "<h3>Per-frame checks</h3>" + _table(["check", "frames per outcome"], chk) +
            '<div class="warn"><b>Explicitly UNKNOWN (not implemented in v0.1):</b> ' +
            esc(", ".join(q["unknown_checks"]) or "none") +
            ". Unknown is not a pass: camera movement, occlusion and out-of-frame animals have not been assessed. "
            "The view is the user's declaration, not an image-based check.</div>")


def evaluation_html(run: D.RunData) -> str:
    ev = D.evaluation_view(run)
    kind = "warn" if ev["status"] == "NOT_EVALUATED" else "note"
    out = [f'<div class="{kind}"><b>Scientific evaluation status: {esc(ev["status"])}</b>'
           f'{"" if ev["loaded"] else " (no evaluation report loaded)"}</div>',
           f'<div class="note">{esc(D.ACCURACY_NOTE)}</div>']
    if ev["reasons"]:
        out.append("<b>Reasons / blockers</b><ul>" + "".join(f"<li>{esc(r)}</li>" for r in ev["reasons"]) + "</ul>")
    for w in ev.get("warnings", []):
        out.append(f'<div class="warn">{esc(w)}</div>')
    if ev["groups"] and "all" in ev["groups"]:
        rows = [(lm, s["n_gt_visible"], _f(s["coverage"]), s["n_norm_eligible"], _f(s["px_error_median"]),
                 _f(s["norm_error_median"]), _f(s["false_positive_on_nonvisible"])) for lm, s in ev["groups"]["all"].items()]
        out.append("<b>Accuracy against independent reference annotations (all clips, evaluation report as loaded)</b>" +
                   _table(["landmark", "n reference", "coverage", "n norm-eligible", "median px error", "median norm. error", "FP on non-visible"], rows, range(1, 7)))
    out.append("<b>Claims</b><ul>" + "".join(f"<li>{esc(c)}</li>" for c in ev["claim_blockers"]) + "</ul>")
    return "".join(out) + limitations_html()


def limitations_html() -> str:
    return "<h3>Limitations</h3><ul>" + "".join(f"<li>{esc(x)}</li>" for x in LIMITATIONS) + (
        "<li>The dashboard and report describe model output and data quality only. They contain no health, pain, activity or "
        "behaviour interpretation, and no composite score.</li></ul>")


def review_html(run: D.RunData, embed_images: bool = False) -> str:
    pairs = D.review_frame_pairs(run)
    if not pairs:
        return '<div class="note">No review frames were written.</div>'
    out = ['<div class="warn"><b>Model-informed difficult-frame review.</b> These frames were selected using model output, so they are '
           "biased by design. They are never part of the independent sample and never enter any evaluation gate.</div>"]
    if not embed_images:
        return out[0] + _table(["frame", "why selected", "raw", "annotated"], [(p["frame_index"], p["reason"], p["raw"].name if p["raw"] else "-", p["overlay"].name if p["overlay"] else "-") for p in pairs], (0,))
    for p in pairs:
        cells = []
        for lab, path in (("raw", p["raw"]), ("annotated", p["overlay"])):
            if path is None:
                cells.append(f"<div>{lab}: missing</div>")
            else:
                b = base64.b64encode(path.read_bytes()).decode()
                cells.append(f'<div>{lab}<br><img class="rf" src="data:image/png;base64,{b}"></div>')
        out.append(f"<h4>frame {p['frame_index']} <small>({esc(p['reason'])})</small></h4><div class=\"grid\">{''.join(cells)}</div>")
    return "".join(out)

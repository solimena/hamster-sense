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


def view_banner_html(run: D.RunData) -> str:
    """Shown wherever raw predictions appear when the declared view is unsupported: explains the 0% 'valid' without calling it low confidence."""
    if run.view_supported:
        return ""
    return (f'<div class="warn"><b>Exploratory only: unsupported camera view ({esc(str(run.metadata["camera_view"]["declared"]))}).</b> '
            f'{esc(D.VIEW_UNSUPPORTED_NOTE)}</div>')


def concepts_html() -> str:
    return ('<div class="grid">'
            f'<div class="note"><b>1. Raw detection coverage</b><br>{esc(D.RAW_COVERAGE_NOTE)}</div>'
            f'<div class="note"><b>2. Confidence-threshold coverage</b><br>{esc(D.THRESHOLD_COVERAGE_NOTE)}</div>'
            f'<div class="note"><b>3. Supported-view eligibility</b><br>{esc(D.ELIGIBILITY_NOTE)}</div>'
            f'<div class="warn"><b>4. Independently validated anatomical accuracy</b><br>{esc(D.ACCURACY_NOTE)}</div></div>'
            f'<div class="note"><b>Model confidence</b> (the line charts): {esc(D.MODEL_CONFIDENCE_NOTE)}</div>')


def _denominator_text(run: D.RunData) -> str:
    d = D.denominators(run)
    if not d["cells"]:
        return "no landmark readings"
    txt = (f"{d['raw_cells']} of {d['cells']} landmark readings ({d['frames']} frames x {d['landmarks']} landmarks, "
           f"{_pct(d['fraction_of_cells'])}) have a raw value")
    if d["tail_landmarks"]:
        txt += (f"; without the {d['tail_landmarks']} tail landmarks: {d['raw_body_cells']} of {d['body_cells']} ({_pct(d['fraction_of_body_cells'])}). "
                "A share of readings is not the share of frames in which the animal was found")
    return txt


def measures_html(run: D.RunData) -> str:
    """The four measures side by side, never merged into one number."""
    m = D.measures(run)
    rows = [
        ("1. Raw detection coverage", f"{_pct(m['raw']['fraction_of_frames'])} of frames ({m['raw']['frames_with_any']} of {m['frames']}) have at least one raw keypoint; "
                                       f"{_denominator_text(run)}"),
        (f"2. Confidence-threshold coverage (threshold {m['threshold']}, not lowered)",
         f"{_pct(m['threshold_coverage']['fraction_of_frames'])} of frames ({m['threshold_coverage']['frames_with_any']} of {m['frames']}) have a keypoint at/above the threshold; "
         f"{_pct(m['threshold_coverage']['fraction_of_raw_cells'])} of raw values" + (" (exploratory: unsupported view)" if m["threshold_coverage"]["exploratory"] else "")),
        ("3. Supported-view eligibility", f"{'YES' if m['view']['supported'] else 'NO'}: declared view {m['view']['declared']}"),
        ("Accepted keypoints (valid=true = 2 AND 3)", f"{m['accepted']['cells']} cells in {m['accepted']['frames_with_any']} frames"
                                                       + ("" if m["view"]["supported"] else " (zero because the view is unsupported, not because of low confidence)")),
        ("4. Independently validated accuracy", m["accuracy"]["status"] + (" — no reference annotations evaluated" if m["accuracy"]["status"] == "NOT_EVALUATED" else "")),
    ]
    return "<h3>The four measures (kept separate)</h3>" + _table(["Measure", "Result"], rows)


def best_frame_html(run: D.RunData) -> str:
    bf = D.best_frame(run)
    if bf is None or bf["overlay"] is None:
        return '<div class="note">No best frame: the model returned no raw keypoint in any eligible frame.</div>'
    b = _thumb_b64(bf["overlay"], 960)  # a JPEG preview; the full-size PNG is in the ZIP (analysis/best_frame_overlay.png)
    t = run.timestamps[bf["frame_index"]] if bf["frame_index"] < len(run.timestamps) else None
    exp = "" if run.view_supported else " EXPLORATORY: unsupported camera view, none of these points is valid."
    return (f'<h3>Best frame (strongest raw prediction)</h3><div class="note">Frame {bf["frame_index"]}' + (f" (t = {t:.2f} s)" if t is not None else "") +
            f': {bf["raw_keypoints"]} raw landmarks, {bf["raw_keypoints_at_or_above_threshold"]} at/above the {bf["threshold"]} threshold, mean raw confidence '
            f'{bf["mean_raw_confidence"]}.{esc(exp)} {esc(bf["caveat"])}. Filled blue = raw at/above threshold but not valid; hollow red = below threshold; '
            "filled green = accepted. Names are the model's native landmark names; no skeleton is drawn.</div>"
            f'<img class="rf" alt="Best frame with raw landmark overlay" style="max-width:100%;height:auto" src="data:image/jpeg;base64,{b}">')


def technical_html(run: D.RunData, max_log_chars: int = 20000) -> str:
    """Collapsed Technical details: timings, throughput, hardware and the model library's captured warnings/logs."""
    t = D.technical(run)
    parts = []
    tm, tp, hw, li = t["timings"], t["throughput"], t["hardware"], t["inference_log"]
    if tm:
        parts.append("<b>Timings (measured, wall-clock)</b>" + _table(["stage", "seconds"], [("frame-quality pass", tm["quality_pass_s"]), ("pose inference (incl. model load / weight download)", tm["inference_s"]),
                                                                                 ("annotated video + frames", tm["render_s"]), ("total pipeline", tm["total_s"])], (1,)) + f'<div class="muted">{esc(tm["note"])}</div>')
    if tp:
        parts.append("<b>Throughput</b>" + _table(["measure", "value"], [("frames analysed", tp["frames"]), ("inference frames/s", tp["inference_frames_per_s"]),
                                                                       ("inference megapixels/s", tp["inference_megapixels_per_s"]), ("end-to-end frames/s", tp["end_to_end_frames_per_s"])], (1,)))
    if hw:
        smi = hw.get("nvidia_smi") or {}
        rows = [("device requested", hw.get("device_requested")), ("CUDA available (torch)", hw.get("cuda_available")), ("GPU", hw.get("cuda_device") or smi.get("name") or "none detected"),
                ("GPU memory / driver", f"{smi.get('memory', 'n/a')} / {smi.get('driver', 'n/a')}"), ("torch / CUDA", f"{hw.get('torch')} / {hw.get('cuda_version')}"),
                ("CPU cores / RAM (GB)", f"{hw.get('cpu_count')} / {hw.get('ram_gb')}"), ("platform", hw.get("platform"))]
        parts.append("<b>Hardware</b>" + _table(["item", "value"], rows))
    if not parts:
        parts.append('<div class="note">This run folder has no recorded timings or hardware (it was made by an earlier version).</div>')
    if t["log_text"] is not None:
        txt = t["log_text"]
        shown = txt if len(txt) <= max_log_chars else txt[:max_log_chars // 2] + f"\n... [{len(txt) - max_log_chars} characters hidden here; the full text is in inference_log.txt] ...\n" + txt[-max_log_chars // 2:]
        parts.append(f"<b>Model library output (warnings and logs)</b><div class=\"muted\">{esc((li or {}).get('note') or '')} "
                     f"{'Truncated at capture time. ' if (li or {}).get('truncated') else ''}Warnings captured: {(li or {}).get('n_warnings', 0)}. Full file: inference_log.txt.</div>"
                     f"<pre style=\"white-space:pre-wrap;max-height:320px;overflow:auto\">{esc(shown)}</pre>")
    else:
        parts.append('<div class="note">No model-library log was captured for this run (the demo model prints none, or the adapter does not provide one).</div>')
    return '<details class="tech"><summary><b>Technical details</b> (timings, hardware, warnings and logs)</summary>' + "".join(parts) + "</details>"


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
    kind = {"zero_detections": "bad", "detections_present_none_accepted": "warn", "detections_present_view_unsupported": "warn"}.get(ds["outcome"], "note")
    headline = {"zero_detections": "ZERO DETECTIONS: the model returned no keypoint in any frame. This is a valid outcome to record, not a success.",
                "detections_present_view_unsupported": "Raw keypoints were returned, but the declared camera view is not supported, so none can be marked valid. "
                                                      "This is about the setup, not about low confidence; the raw points are exploratory only.",
                "detections_present_none_accepted": "Raw detections exist but none reached the pipeline threshold.",
                "accepted_keypoints_present": "Accepted keypoints are present in some frames (see coverage). This describes model output only."}[ds["outcome"]]
    out.append(f'<div class="{kind}"><b>{esc(headline)}</b></div>')
    out.append(measures_html(run))
    out.append(_table(["Measure", "Frames"], [
        ("total", ds["frames_total"]), ("with any raw keypoint", ds["frames_with_any_raw_keypoint"]),
        ("with at least one accepted keypoint", ds["frames_with_accepted_keypoint"]),
        ("no detection", ds["frames_no_detection"]), ("not processed", ds["frames_not_processed"]),
        ("accepted keypoints (all landmarks)", ds["accepted_keypoints_total"])], (1,)))
    for w in o["warnings"]:
        out.append(f'<div class="warn">{esc(w)}</div>')
    return "".join(out)


def coverage_html(run: D.RunData) -> str:
    rows = [(r["landmark"], r["frames"], r["raw"], _pct(r["raw_coverage"]), r["at_or_above"], _pct(r["threshold_coverage"]), r["accepted"], _pct(r["coverage"]),
             r["n_missing"], r["n_invalid_prediction"], r["n_no_detection"], r["n_not_processed"]) for r in D.coverage_table(run)]
    return (view_banner_html(run) + f'<div class="note">{esc(D.RAW_COVERAGE_NOTE)} {esc(D.THRESHOLD_COVERAGE_NOTE)} “accepted / valid” additionally needs a supported view. '
            "None of these is accuracy.</div>" +
            _table(["landmark", "frames", "raw", "raw coverage", f"raw >= {run.pipeline_threshold}", "threshold coverage", "accepted (valid)", "valid share",
                    "missing", "invalid", "no detection", "not processed"], rows, range(1, 12)))


def observations_html(run: D.RunData) -> str:
    raw = D.raw_observation_totals(run)
    t = D.observation_totals(run)
    rows_raw = [(s, D.RAW_TEXT[s], raw["counts"][s], _pct(raw["fractions"][s])) for s in D.RAW_ORDER]
    rows = [(s, D.STATUS_TEXT[s], t["counts"][s], _pct(t["fractions"][s])) for s in D.STATUS_ORDER]
    return (view_banner_html(run) + '<div class="note">Every (frame, landmark) cell has exactly one class. Missing, invalid and unavailable observations are unknown '
            'values, never evidence of inactivity.</div><b>Raw view (what the model returned, independent of the camera view)</b>' +
            _table(["class", "meaning", "cells", "share"], rows_raw, (2, 3)) +
            '<b>Export status (what the CSV records; an unsupported view turns every raw value into <i>unsupported_view</i> and hides the confidence distinction, '
            "which is why the raw view above exists)</b>" + _table(["status", "meaning", "cells", "share"], rows, (2, 3)))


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


def _thumb_b64(path, max_px: int) -> str:
    """Downscaled JPEG as base64: keeps the notebook message small (full-size PNGs of tall phone frames made the page tens of MB)."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        return base64.b64encode(path.read_bytes()).decode()
    h, w = img.shape[:2]
    k = max_px / max(h, w)
    if k < 1:
        img = cv2.resize(img, (round(w * k), round(h * k)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf.tobytes() if ok else path.read_bytes()).decode()


def review_html(run: D.RunData, embed_images: bool = False, max_images: int | None = None, max_px: int | None = None) -> str:
    """``max_images``/``max_px`` bound what is embedded (notebook); the full-size PNGs stay in the ZIP. None = embed everything at full size."""
    pairs = D.review_frame_pairs(run)
    if not pairs:
        return '<div class="note">No review frames were written.</div>'
    out = ['<div class="warn"><b>Model-informed difficult-frame review.</b> These frames were selected using model output, so they are '
           "biased by design. They are never part of the independent sample and never enter any evaluation gate.</div>"]
    if not run.view_supported:
        out.append(view_banner_html(run))
    if not embed_images:
        return "".join(out) + _table(["frame", "why selected", "raw", "annotated"], [(p["frame_index"], p["reason"], p["raw"].name if p["raw"] else "-", p["overlay"].name if p["overlay"] else "-") for p in pairs], (0,))
    shown = pairs if max_images is None else pairs[:max_images]
    if len(shown) < len(pairs):
        out.append(f'<div class="note">Showing {len(shown)} of {len(pairs)} review frames as small previews; all of them, at full size, are in the ZIP (analysis/review_frames).</div>')
    for p in shown:
        cells = []
        for lab, path in (("raw", p["raw"]), ("annotated", p["overlay"])):
            if path is None:
                cells.append(f"<div>{lab}: missing</div>")
            elif max_px:
                cells.append(f'<div>{lab}<br><img class="rf" src="data:image/jpeg;base64,{_thumb_b64(path, max_px)}"></div>')
            else:
                b = base64.b64encode(path.read_bytes()).decode()
                cells.append(f'<div>{lab}<br><img class="rf" src="data:image/png;base64,{b}"></div>')
        out.append(f"<h4>frame {p['frame_index']} <small>({esc(p['reason'])})</small></h4><div class=\"grid\">{''.join(cells)}</div>")
    return "".join(out)

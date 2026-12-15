"""Evaluation of predictions against manual annotations (FR-05, docs/VALIDATION.md).

No annotations -> NOT_EVALUATED, no numbers. Thresholds are experimental engineering gates,
not clinical or literature-derived. The acceptance confidence threshold must be supplied
explicitly (chosen on tuning clips); it is never tuned on held-out frames here.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from hamstersense.report.exports import read_pose_csv
from hamstersense.schema import SCHEMA_VERSION
from hamstersense.validation.annotations import CORE_LANDMARKS, read_annotations
from hamstersense.validation.mapping import MAPPINGS

GATE = {"min_coverage": 0.80, "max_median_norm_error": 0.10, "status": "experimental, not clinical"}
PILOT_TARGET = {"min_clips": 3, "min_annotated_frames": 60}
SWEEP = [round(0.1 * k, 1) for k in range(10)]
NOT_EVALUATED = "NOT_EVALUATED"


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pct(vals: list[float], q: float):
    return float(np.percentile(vals, q)) if vals else None


def _round(v, n=4):
    return None if v is None else round(float(v), n)


def _body_lengths(ann: list[dict]) -> dict[tuple[str, int], float]:
    pts: dict[tuple[str, int], dict[str, tuple[float, float]]] = defaultdict(dict)
    for a in ann:
        if a["status"] == "visible" and a["landmark"] in ("snout", "tail_base"):
            pts[(a["session_id"], a["frame_index"])][a["landmark"]] = (a["x_px"], a["y_px"])
    out = {}
    for k, d in pts.items():
        if "snout" in d and "tail_base" in d:
            bl = math.dist(d["snout"], d["tail_base"])
            if bl > 0:
                out[k] = bl
    return out


def _landmark_stats(items: list[dict], threshold: float, within_norm: float) -> dict:
    """items: annotation rows with attached 'pred' (row or None) and 'bl' (float or None)."""
    vis = [i for i in items if i["status"] == "visible"]
    nonvis = [i for i in items if i["status"] != "visible"]

    def accepted(p):
        return p is not None and p["x_px"] is not None and p["confidence"] is not None \
            and p["confidence"] >= threshold and p["status"] != "unsupported_view"  # fmt: skip

    acc = [i for i in vis if accepted(i["pred"])]
    px, norm = [], []
    for i in acc:
        e = math.dist((i["x_px"], i["y_px"]), (i["pred"]["x_px"], i["pred"]["y_px"]))
        px.append(e)
        if i["bl"]:
            norm.append(e / i["bl"])
    within = sum(1 for n in norm if n <= within_norm)
    fp = sum(1 for i in nonvis if accepted(i["pred"]))
    n_vis = len(vis)
    return {
        "n_gt_visible": n_vis,
        "n_accepted_on_visible": len(acc),
        "coverage": _round(len(acc) / n_vis) if n_vis else None,
        "missingness": _round(1 - len(acc) / n_vis) if n_vis else None,
        "px_error_median": _round(_pct(px, 50)),
        "px_error_p90": _round(_pct(px, 90)),
        "n_with_body_length": len(norm),
        "norm_error_median": _round(_pct(norm, 50)),
        "norm_error_p90": _round(_pct(norm, 90)),
        "within_norm_threshold_fraction_of_visible": _round(within / n_vis) if n_vis else None,
        "n_nonvisible_gt": len(nonvis),
        "false_positive_on_nonvisible": _round(fp / len(nonvis)) if nonvis else None,
    }


def evaluate(
    annotations_path: str | Path | None,
    pose_paths: list[str | Path],
    mapping_name: str,
    accept_threshold: float | None = None,
    within_norm: float = 0.10,
    data_origin: str = "unspecified",
) -> dict:
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "gate_definition": GATE,
        "pilot_target": PILOT_TARGET,
        "status": NOT_EVALUATED,
        "reasons": [],
        "disclaimer": "Descriptive pose-accuracy statistics only. No health, pain or behaviour inference.",
        "data_origin": data_origin,
    }
    if mapping_name not in MAPPINGS:
        raise ValueError(f"unknown mapping {mapping_name!r}; choose from {sorted(MAPPINGS)}")
    mp = MAPPINGS[mapping_name]
    report["landmark_mapping"] = {"name": mapping_name, **mp}
    if annotations_path is None:
        report["reasons"].append("no manual annotations provided")
        return report
    ann, blank = read_annotations(annotations_path)
    report["unannotated_template_rows_ignored"] = blank
    if not ann:
        report["reasons"].append("annotation file contains no annotated rows")
        return report

    pose: list[dict] = []
    for p in pose_paths:
        pose.extend(read_pose_csv(p))
    model_ids = sorted({r["model_id"] for r in pose})
    if len(model_ids) > 1:
        raise ValueError(f"predictions come from several models {model_ids}; evaluate one model at a time")
    if any(m.startswith("synthetic-") for m in model_ids) or data_origin == "synthetic":
        report["warnings"] = ["synthetic data: results verify the evaluator only, not any model or animal"]
    pidx = {(r["session_id"], r["frame_index"], r["landmark"]): r for r in pose}
    bls = _body_lengths(ann)
    items = []
    for a in ann:
        if a["landmark"] not in CORE_LANDMARKS:
            continue
        key = (a["session_id"], a["frame_index"])
        items.append({**a, "pred": pidx.get((a["session_id"], a["frame_index"], mp["map"][a["landmark"]])),
                      "bl": bls.get(key)})  # fmt: skip

    sessions = sorted({a["session_id"] for a in ann})
    frames = {(a["session_id"], a["frame_index"]) for a in ann}
    report["inputs"] = {
        "annotations_sha256": _sha(annotations_path),
        "predictions_sha256": {Path(p).name: _sha(p) for p in pose_paths},
        "model_ids": model_ids,
        "sessions": sessions,
        "annotated_frames": len(frames),
        "body_length_denominator": "per-frame manual distance snout->tail_base (both must be visible); else norm error unknown",
        "within_norm_threshold": within_norm,
    }
    report["accept_threshold"] = accept_threshold
    thr_used = accept_threshold if accept_threshold is not None else 0.0
    report["note_threshold"] = (
        "accept_threshold not provided: per-group tables use threshold 0.0 (any prediction) and gate is NOT_EVALUATED"
        if accept_threshold is None else "accept_threshold supplied by the user; must come from tuning clips only"
    )  # fmt: skip

    groups: dict[str, list[dict]] = {"all": items}
    for s in ("tuning", "heldout"):
        groups[f"split:{s}"] = [i for i in items if i["split"] == s]
    for s in sessions:
        groups[f"clip:{s}"] = [i for i in items if i["session_id"] == s]
    report["groups"], report["sweep"] = {}, {}
    for g, its in groups.items():
        if not its:
            continue
        report["groups"][g] = {lm: _landmark_stats([i for i in its if i["landmark"] == lm], thr_used, within_norm)
                               for lm in CORE_LANDMARKS}  # fmt: skip
        report["sweep"][g] = {
            lm: [
                {"threshold": t, **{k: v for k, v in _landmark_stats([i for i in its if i["landmark"] == lm], t, within_norm).items()
                                     if k in ("coverage", "n_accepted_on_visible", "px_error_median", "norm_error_median",
                                              "false_positive_on_nonvisible")}}
                for t in SWEEP
            ]
            for lm in CORE_LANDMARKS
        }  # fmt: skip

    # Gate (held-out only)
    reasons = report["reasons"]
    held = [i for i in items if i["split"] == "heldout"]
    held_sessions = sorted({i["session_id"] for i in held})
    report["heldout_sessions"] = held_sessions
    if accept_threshold is None:
        reasons.append("accept_threshold not provided (must be chosen on tuning clips)")
    if not held:
        reasons.append("no held-out annotations")
    if len(sessions) < PILOT_TARGET["min_clips"]:
        reasons.append(f"fewer than {PILOT_TARGET['min_clips']} annotated clips ({len(sessions)})")
    if len(frames) < PILOT_TARGET["min_annotated_frames"]:
        reasons.append(f"fewer than {PILOT_TARGET['min_annotated_frames']} annotated frames ({len(frames)})")
    if held:
        for lm in CORE_LANDMARKS:
            if not any(i["landmark"] == lm and i["status"] == "visible" for i in held):
                reasons.append(f"no visible held-out ground truth for {lm}")
    if reasons:
        report["status"] = NOT_EVALUATED
        return report
    per = {}
    for lm in CORE_LANDMARKS:
        st = report["groups"]["split:heldout"][lm]
        ok_cov = st["coverage"] is not None and st["coverage"] >= GATE["min_coverage"]
        ok_err = st["norm_error_median"] is not None and st["norm_error_median"] <= GATE["max_median_norm_error"]
        per[lm] = {"coverage_ok": ok_cov, "median_norm_error_ok": ok_err, "pass": bool(ok_cov and ok_err)}
    report["gate_per_landmark"] = per
    report["status"] = "PASS" if all(v["pass"] for v in per.values()) else "FAIL"
    report["gate_caveat"] = ("Exploratory engineering gate; high-error tails and occlusion failures must still be "
                             "reviewed manually; a FAIL is a valid scientific result (docs/SPECIFICATION.md).")  # fmt: skip
    return report


def to_markdown(rep: dict) -> str:
    lines = [f"# HamsterSense evaluation: {rep['status']}", "", rep["disclaimer"], ""]
    if rep["status"] == NOT_EVALUATED:
        lines += ["## Reasons"] + [f"- {r}" for r in rep["reasons"]] + [""]
    for w in rep.get("warnings", []):
        lines.append(f"**WARNING:** {w}")
    if "groups" in rep:
        lines += ["", f"Acceptance threshold: {rep['accept_threshold']} ({rep['note_threshold']})", "",
                  "| group | landmark | n visible GT | coverage | median px | p90 px | median norm | p90 norm | FP non-visible |",
                  "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
        for g, lms in rep["groups"].items():
            for lm, s in lms.items():
                lines.append(f"| {g} | {lm} | {s['n_gt_visible']} | {s['coverage']} | {s['px_error_median']} | "
                             f"{s['px_error_p90']} | {s['norm_error_median']} | {s['norm_error_p90']} | "
                             f"{s['false_positive_on_nonvisible']} |")  # fmt: skip
    return "\n".join(lines) + "\n"

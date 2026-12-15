"""Evaluation of predictions against manual annotations (FR-05, docs/VALIDATION.md).

Integrity rules (PR #3 review):
* Annotations are bound to source clips by SHA-256; a clip may appear in one split and one session only;
  tuning and held-out must be disjoint by source hash; a tuning set is required.
* Malformed schema, duplicate keys, non-finite or out-of-range values are rejected (EvaluationInputError).
* Gate statistics come from unrounded values over *independent, predeclared* frames only. Model-informed
  (difficult-frame) review is reported separately and never gated.
* Absent predictions count as failures among eligible reference points; a missing normalization
  denominator stays unknown (never imputed) and its counts are reported.
* Synthetic/unspecified provenance, an unconfirmed landmark mapping, a missing threshold or insufficient
  sample sizes give NOT_EVALUATED, never a PASS/FAIL. Even GATE_MET is not scientific validation.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

from hamstersense.report.exports import read_pose_csv
from hamstersense.schema import SCHEMA_VERSION
from hamstersense.validation.annotations import CORE_LANDMARKS, AnnotationError, read_annotations
from hamstersense.validation.mapping import load_mapping
from hamstersense.validation.sampling import read_sample

GATE = {"min_coverage": 0.80, "max_median_norm_error": 0.10, "status": "experimental, not clinical"}
# Engineering minimums with no statistical derivation; revise transparently before further testing.
MIN_SAMPLES = {
    "min_clips": 3,
    "min_independent_frames": 60,
    "min_tuning_clips": 1,
    "min_heldout_clips": 1,
    "min_heldout_visible_per_core_landmark": 15,
    "min_heldout_norm_eligible_per_core_landmark": 15,
    "min_norm_eligible_fraction": 0.5,
    "status": "experimental engineering minimums, not derived from statistics",
}
SWEEP = [round(0.1 * k, 1) for k in range(10)]
NOT_EVALUATED, GATE_MET, GATE_NOT_MET = "NOT_EVALUATED", "GATE_MET", "GATE_NOT_MET"
DATA_ORIGINS = ("real", "synthetic", "unspecified")


class EvaluationInputError(ValueError):
    """Inputs are malformed or violate evaluation-integrity rules (leakage, duplicates, mismatches)."""


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _pct(vals: list[float], q: float):
    return float(np.percentile(vals, q)) if vals else None


def _display(stats: dict) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stats.items()}


def _load_run(pose_path: str | Path) -> dict:
    p = Path(pose_path)
    mp = p.with_name("metadata.json")
    if not mp.is_file():
        raise EvaluationInputError(f"{p}: metadata.json must sit next to the pose CSV (source hash, frame size)")
    try:
        meta = json.loads(mp.read_text())
        sid, sha = meta["session_id"], meta["source"]["sha256"]
        w, h = int(meta["video"]["width_px"]), int(meta["video"]["height_px"])
        n_frames = int(meta["video"]["frame_count_decoded"])
        model = meta["model"]
        started = datetime.fromisoformat(meta["processing"]["started_utc"])
        model_id, scientific, native = model["model_id"], model["is_scientific_inference"], set(model["native_landmarks"])
    except (KeyError, TypeError, ValueError) as e:
        raise EvaluationInputError(f"{mp}: malformed metadata ({type(e).__name__}: {e})") from e
    if str(meta.get("schema_version", "")).split(".")[0] != SCHEMA_VERSION.split(".")[0]:
        raise EvaluationInputError(f"{mp}: unsupported schema_version {meta.get('schema_version')!r}")
    try:
        rows = read_pose_csv(p, frame_size=(w, h))
    except ValueError as e:
        raise EvaluationInputError(str(e)) from e
    for r in rows:
        if r["session_id"] != sid or r["model_id"] != model_id:
            raise EvaluationInputError(f"{p}: rows disagree with metadata.json (session_id/model_id)")
        if r["frame_index"] >= n_frames:
            raise EvaluationInputError(f"{p}: frame_index {r['frame_index']} >= frame count {n_frames}")
    return {"path": str(p), "rows": rows, "session_id": sid, "sha": sha, "n_frames": n_frames, "w": w, "h": h,
            "model_id": model_id, "scientific": bool(scientific), "native": native, "started": started,
            "sha256_pose": _sha(p), "sha256_meta": _sha(mp)}  # fmt: skip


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


def _accepted(p, threshold: float) -> bool:
    return (p is not None and p["x_px"] is not None and p["confidence"] is not None
            and p["confidence"] >= threshold and p["status"] != "unsupported_view")  # fmt: skip


def _landmark_stats(items: list[dict], threshold: float, within_norm: float) -> dict:
    """Raw (unrounded) statistics. items: annotation rows with attached 'pred' and 'bl'."""
    vis = [i for i in items if i["status"] == "visible"]
    nonvis = [i for i in items if i["status"] != "visible"]
    acc = [i for i in vis if _accepted(i["pred"], threshold)]
    elig = [i for i in vis if i["bl"]]
    elig_acc = [i for i in elig if _accepted(i["pred"], threshold)]
    px = [math.dist((i["x_px"], i["y_px"]), (i["pred"]["x_px"], i["pred"]["y_px"])) for i in acc]
    norm = [math.dist((i["x_px"], i["y_px"]), (i["pred"]["x_px"], i["pred"]["y_px"])) / i["bl"] for i in elig_acc]
    n_vis = len(vis)
    return {
        "n_gt_visible": n_vis,
        "n_accepted_on_visible": len(acc),
        "coverage": len(acc) / n_vis if n_vis else None,
        "missingness": 1 - len(acc) / n_vis if n_vis else None,
        "px_error_median": _pct(px, 50),
        "px_error_p90": _pct(px, 90),
        "n_norm_eligible": len(elig),
        "n_norm_eligible_accepted": len(elig_acc),
        "norm_eligible_fraction": len(elig) / n_vis if n_vis else None,
        "norm_error_median": _pct(norm, 50),
        "norm_error_p90": _pct(norm, 90),
        # absent predictions count as failures among eligible reference points:
        "within_norm_fraction_of_eligible": sum(1 for n in norm if n <= within_norm) / len(elig) if elig else None,
        "n_nonvisible_gt": len(nonvis),
        "false_positive_on_nonvisible": sum(1 for i in nonvis if _accepted(i["pred"], threshold)) / len(nonvis) if nonvis else None,
    }  # fmt: skip


def _group_stats(items: list[dict], threshold: float, within_norm: float) -> dict[str, dict]:
    return {lm: _landmark_stats([i for i in items if i["landmark"] == lm], threshold, within_norm) for lm in CORE_LANDMARKS}


def evaluate(
    annotations_path: str | Path | None,
    pose_paths: list[str | Path],
    mapping: str,
    accept_threshold: float | None = None,
    within_norm: float = 0.10,
    data_origin: str = "unspecified",
    sample_paths: list[str | Path] | tuple = (),
) -> dict:
    if data_origin not in DATA_ORIGINS:
        raise ValueError(f"data_origin must be one of {DATA_ORIGINS}")
    if accept_threshold is not None and not 0.0 <= accept_threshold <= 1.0:
        raise ValueError("accept_threshold must be within [0, 1]")
    mp = load_mapping(mapping)
    reasons: list[str] = []
    report: dict = {
        "schema_version": SCHEMA_VERSION,
        "gate_definition": GATE,
        "minimum_sample_requirements": MIN_SAMPLES,
        "status": NOT_EVALUATED,
        "reasons": reasons,
        "scientific_validation_claimed": False,
        "claim_blockers": [
            "real-model inference outcome and failure-case review by a human are required",
            "independent second-annotator agreement is not assessed by this tool",
            "the gate is an exploratory engineering threshold with no confidence intervals",
        ],
        "disclaimer": "Descriptive pose-accuracy statistics only. No health, pain or behaviour inference.",
        "data_origin": data_origin,
        "landmark_mapping": {k: v for k, v in mp.items() if k != "map"} | {"map": mp["map"]},
    }
    if annotations_path is None:
        reasons.append("no manual annotations provided")
        return report
    try:
        ann, blank = read_annotations(annotations_path)
    except AnnotationError as e:
        raise EvaluationInputError(str(e)) from e
    report["unannotated_template_rows_ignored"] = blank
    if not ann:
        reasons.append("annotation file contains no annotated rows")
        return report

    # ---- predictions: load, cross-check, leakage
    runs: dict[str, dict] = {}
    for p in pose_paths:
        run = _load_run(p)
        if run["session_id"] in runs:
            raise EvaluationInputError(f"duplicate prediction runs for session {run['session_id']!r}")
        runs[run["session_id"]] = run
    by_sha: dict[str, list[str]] = defaultdict(list)
    for sid, r in runs.items():
        by_sha[r["sha"]].append(sid)
    for sha, sids in by_sha.items():
        if len(sids) > 1:
            raise EvaluationInputError(f"duplicate source clip {sha[:12]} under sessions {sorted(sids)}")
    model_ids = sorted({r["model_id"] for r in runs.values()})
    if len(model_ids) > 1:
        raise EvaluationInputError(f"predictions come from several models {model_ids}; evaluate one model at a time")
    annotated = sorted({a["session_id"] for a in ann})
    for sid in annotated:
        if sid not in runs:
            raise EvaluationInputError(f"annotated session {sid!r} has no prediction run")
    for sid in annotated:
        run = runs[sid]
        a_sha = next(a["source_sha256"] for a in ann if a["session_id"] == sid)
        if a_sha != run["sha"]:
            raise EvaluationInputError(f"session {sid!r}: annotation source hash differs from the predicted clip")
    for a in ann:
        run = runs[a["session_id"]]
        if a["frame_index"] >= run["n_frames"]:
            raise EvaluationInputError(f"{a['session_id']}: annotated frame {a['frame_index']} >= frame count")
        if a["status"] == "visible" and not (0 <= a["x_px"] < run["w"] and 0 <= a["y_px"] < run["h"]):
            raise EvaluationInputError(f"{a['session_id']} frame {a['frame_index']}: annotation outside the frame")
    if model_ids:
        native = next(iter(runs.values()))["native"]
        missing = [v for v in mp["map"].values() if v not in native]
        if missing:
            raise EvaluationInputError(f"mapping targets {missing} are not native landmarks of {model_ids[0]}")
    split_by_sha: dict[str, set] = defaultdict(set)
    for a in ann:
        split_by_sha[a["source_sha256"]].add(a["split"])
    if any(len(v) > 1 for v in split_by_sha.values()):  # defensive; also enforced per session by the reader
        raise EvaluationInputError("a source clip appears in both tuning and held-out")

    # ---- declared samples
    samples: dict[str, dict] = {}
    for sp in sample_paths:
        try:
            d = read_sample(sp)
        except (ValueError, KeyError, OSError) as e:
            raise EvaluationInputError(str(e)) from e
        if d["session_id"] in samples:
            raise EvaluationInputError(f"two declared samples for session {d['session_id']!r}")
        samples[d["session_id"]] = d
    blockers: list[str] = []  # provenance / protocol blockers
    undeclared_unannotated: dict[str, list[int]] = {}
    for sid in annotated:
        ind_frames = {a["frame_index"] for a in ann if a["session_id"] == sid and a["sample_kind"] == "independent"}
        if not ind_frames:
            continue
        s = samples.get(sid)
        if s is None:
            blockers.append(f"{sid}: independent frames are not verifiable (no declared sample JSON supplied)")
            continue
        if s["source_sha256"] != runs[sid]["sha"]:
            raise EvaluationInputError(f"{sid}: declared sample belongs to a different source clip")
        outside = sorted(ind_frames - set(s["frame_indices"]))
        if outside:
            raise EvaluationInputError(f"{sid}: independent annotations outside the declared sample: {outside[:10]}")
        core_rows = {(a["frame_index"], a["landmark"]) for a in ann if a["session_id"] == sid and a["sample_kind"] == "independent"}
        unannotated = sorted(f for f in s["frame_indices"] if any((f, lm) not in core_rows for lm in CORE_LANDMARKS))
        if unannotated:
            undeclared_unannotated[sid] = unannotated
            blockers.append(f"{sid}: {len(unannotated)} declared sample frame(s) not annotated for all core landmarks "
                            "(dropping frames would bias the estimate)")
        if datetime.fromisoformat(s["created_utc"]) > runs[sid]["started"]:
            blockers.append(f"{sid}: sample declared after the pose run started, so it was not predeclared")

    # ---- items
    bls = _body_lengths(ann)
    pidx = {(r["session_id"], r["frame_index"], r["landmark"]): r for run in runs.values() for r in run["rows"]}
    items = [{**a, "pred": pidx.get((a["session_id"], a["frame_index"], mp["map"][a["landmark"]])),
              "bl": bls.get((a["session_id"], a["frame_index"]))}
             for a in ann if a["landmark"] in CORE_LANDMARKS]  # fmt: skip
    indep = [i for i in items if i["sample_kind"] == "independent"]
    informed = [i for i in items if i["sample_kind"] == "model_informed"]
    sessions_ind = sorted({i["session_id"] for i in indep})
    frames_ind = {(i["session_id"], i["frame_index"]) for i in indep}
    annotators = sorted({a["annotator"] for a in ann})
    report["inputs"] = {
        "annotations_sha256": _sha(annotations_path),
        "predictions": [{"path": r["path"], "sha256": r["sha256_pose"], "metadata_sha256": r["sha256_meta"],
                         "session_id": r["session_id"], "source_sha256": r["sha"]} for r in runs.values()],  # fmt: skip
        "declared_samples": {sid: {"source_sha256": s["source_sha256"], "seed": s["seed"], "n": s["n"],
                                   "created_utc": s["created_utc"]} for sid, s in samples.items()},  # fmt: skip
        "model_ids": model_ids,
        "annotated_sessions": annotated,
        "independent_sessions": sessions_ind,
        "independent_annotated_frames": len(frames_ind),
        "model_informed_annotated_frames": len({(i["session_id"], i["frame_index"]) for i in informed}),
        "annotators": annotators,
        "second_annotator_agreement": "not assessed",
        "body_length_denominator": "per-frame manual distance snout->tail_base (both visible); else unknown, never imputed",
        "within_norm_threshold": within_norm,
        "declared_frames_unannotated": undeclared_unannotated,
    }
    thr_used = accept_threshold if accept_threshold is not None else 0.0
    report["accept_threshold"] = accept_threshold
    report["note_threshold"] = (
        "accept_threshold not provided: tables use threshold 0.0 (any prediction)"
        if accept_threshold is None else
        "accept_threshold supplied by the user; it must have been chosen on tuning clips only")  # fmt: skip

    raw: dict[str, dict] = {}
    groups = {"all": indep, **{f"split:{s}": [i for i in indep if i["split"] == s] for s in ("tuning", "heldout")},
              **{f"clip:{s}": [i for i in indep if i["session_id"] == s] for s in sessions_ind}}  # fmt: skip
    report["groups"], report["sweep"] = {}, {}
    for g, its in groups.items():
        if not its:
            continue
        raw[g] = _group_stats(its, thr_used, within_norm)
        report["groups"][g] = {lm: _display(s) for lm, s in raw[g].items()}
        report["sweep"][g] = {
            lm: [{"threshold": t, **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in
                                      _landmark_stats([i for i in its if i["landmark"] == lm], t, within_norm).items()
                                      if k in ("coverage", "n_accepted_on_visible", "px_error_median",
                                               "norm_error_median", "false_positive_on_nonvisible")}}
                 for t in SWEEP] for lm in CORE_LANDMARKS}  # fmt: skip
    # Difficult-frame (model-informed) review: separate, descriptive, never gated.
    report["model_informed_review"] = (
        {"note": "frames chosen using model output; biased by design; excluded from every gate/threshold choice",
         "all": {lm: _display(s) for lm, s in _group_stats(informed, thr_used, within_norm).items()}}
        if informed else None)  # fmt: skip

    # ---- gate prerequisites
    numeric: list[str] = []
    clips_by_split = {s: sorted({i["session_id"] for i in indep if i["split"] == s}) for s in ("tuning", "heldout")}
    if len(sessions_ind) < MIN_SAMPLES["min_clips"]:
        numeric.append(f"fewer than {MIN_SAMPLES['min_clips']} annotated clips with independent frames ({len(sessions_ind)})")
    if len(frames_ind) < MIN_SAMPLES["min_independent_frames"]:
        numeric.append(f"fewer than {MIN_SAMPLES['min_independent_frames']} independent annotated frames ({len(frames_ind)})")
    if len(clips_by_split["tuning"]) < MIN_SAMPLES["min_tuning_clips"]:
        numeric.append("no tuning clip: a tuning set is required to choose the confidence threshold")
    if len(clips_by_split["heldout"]) < MIN_SAMPLES["min_heldout_clips"]:
        numeric.append("no held-out clip with independent frames")
    if "split:heldout" in raw:
        for lm, s in raw["split:heldout"].items():
            if s["n_gt_visible"] < MIN_SAMPLES["min_heldout_visible_per_core_landmark"]:
                numeric.append(f"{lm}: only {s['n_gt_visible']} visible held-out reference points "
                               f"(need {MIN_SAMPLES['min_heldout_visible_per_core_landmark']})")
            elif s["n_norm_eligible"] < MIN_SAMPLES["min_heldout_norm_eligible_per_core_landmark"] \
                    or s["norm_eligible_fraction"] < MIN_SAMPLES["min_norm_eligible_fraction"]:  # fmt: skip
                numeric.append(f"{lm}: only {s['n_norm_eligible']} of {s['n_gt_visible']} held-out reference points "
                               "have a valid body-length denominator (sparse normalization)")
    other: list[str] = list(blockers)
    if accept_threshold is None:
        other.append("accept_threshold not provided (must be chosen on tuning clips only)")
    if not mp["confirmed"]:
        other.append(f"landmark mapping {mp['name']!r} is not confirmed by a human (docs/LANDMARKS.md)")
    if data_origin != "real":
        other.append(f"data_origin is {data_origin!r}: only explicitly real annotated recordings can produce a gate result")
    if not all(r["scientific"] for r in runs.values()):
        other.append("predictions are not from a scientific model (synthetic replay or similar)")
    if data_origin == "synthetic" or any(m.startswith("synthetic-") for m in model_ids):
        report["warnings"] = ["synthetic data: results verify the evaluator only, not any model or animal"]
    reasons.extend(numeric + other)

    if "split:heldout" in raw and not numeric:
        per = {}
        for lm, s in raw["split:heldout"].items():
            ok_cov = s["coverage"] >= GATE["min_coverage"]  # unrounded
            ok_err = s["norm_error_median"] is not None and s["norm_error_median"] <= GATE["max_median_norm_error"]
            per[lm] = {"coverage_ok": bool(ok_cov), "median_norm_error_ok": bool(ok_err), "pass": bool(ok_cov and ok_err)}
        key = "gate_per_landmark" if not other else "gate_dry_run_NOT_A_RESULT"
        report[key] = per
        if not other:
            report["status"] = GATE_MET if all(v["pass"] for v in per.values()) else GATE_NOT_MET
            report["gate_caveat"] = ("Exploratory engineering gate, not scientific validation: high-error tails and "
                                     "occlusion failures must be reviewed manually; GATE_NOT_MET is a valid scientific "
                                     "result (docs/SPECIFICATION.md).")  # fmt: skip
    return report


def _row(g: str, lm: str, s: dict) -> str:
    return (f"| {g} | {lm} | {s['n_gt_visible']} | {s['coverage']} | {s['n_norm_eligible']} | "
            f"{s['px_error_median']} | {s['px_error_p90']} | {s['norm_error_median']} | {s['norm_error_p90']} | "
            f"{s['within_norm_fraction_of_eligible']} | {s['false_positive_on_nonvisible']} |")  # fmt: skip


def to_markdown(rep: dict) -> str:
    lines = [f"# HamsterSense evaluation: {rep['status']}", "", rep["disclaimer"], "",
             "**Scientific validation is NOT claimed.** " + "; ".join(rep["claim_blockers"]) + ".", ""]  # fmt: skip
    if rep["reasons"]:
        lines += ["## Reasons / blockers"] + [f"- {r}" for r in rep["reasons"]] + [""]
    for w in rep.get("warnings", []):
        lines.append(f"**WARNING:** {w}")
    head = ["| group | landmark | n visible GT | coverage | n norm-eligible | median px | p90 px | median norm | p90 norm "
            "| within-norm of eligible | FP non-visible |", "|---|---|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    if "groups" in rep:
        lines += ["", f"Acceptance threshold: {rep['accept_threshold']} ({rep['note_threshold']})", "",
                  "## Independent predeclared sample"] + head  # fmt: skip
        lines += [_row(g, lm, s) for g, lms in rep["groups"].items() for lm, s in lms.items()]
    if rep.get("model_informed_review"):
        lines += ["", "## Difficult-frame (model-informed) review: separate, biased by design, never gated"] + head
        lines += [_row("model_informed", lm, s) for lm, s in rep["model_informed_review"]["all"].items()]
    return "\n".join(lines) + "\n"

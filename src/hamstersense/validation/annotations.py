"""Manual annotation template and strict reader (docs/VALIDATION.md, docs/LANDMARKS.md)."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

from hamstersense.schema import ANNOTATION_SCHEMA_VERSION

ANNOTATION_COLUMNS = [
    "schema_version", "session_id", "source_sha256", "split", "sample_kind", "frame_index",
    "landmark", "status", "x_px", "y_px", "annotator", "notes",
]  # fmt: skip
CORE_LANDMARKS = ("snout", "left_ear_base", "right_ear_base", "torso_center")
ANCHOR_LANDMARKS = ("tail_base",)  # used only as the body-length anchor together with snout
ALL_LANDMARKS = CORE_LANDMARKS + ANCHOR_LANDMARKS
STATUS_VALUES = ("visible", "occluded", "not_applicable")
SPLITS = ("tuning", "heldout")
# independent: frames from a sample declared from video metadata only (see sampling.py).
# model_informed: frames chosen with model output (difficult-frame review); reported separately, never gated.
SAMPLE_KINDS = ("independent", "model_informed")
_SHA = re.compile(r"^[0-9a-f]{64}$")


class AnnotationError(ValueError):
    """Malformed or inconsistent annotation input."""


def write_template(
    path: str | Path, session_id: str, source_sha256: str, frame_indices: list[int],
    split: str = "", sample_kind: str = "independent",
) -> int:  # fmt: skip
    """Write an empty template: one row per (frame, landmark); the annotator fills status/x/y/annotator.

    Coordinates are pixels of the RAW review PNG / decoded frame, origin top-left (same as pose.csv).
    left/right refer to the ANIMAL's left/right. Mark occluded/not_applicable instead of guessing.
    """
    if split not in ("",) + SPLITS:
        raise AnnotationError(f"split must be one of {SPLITS} (or empty to fill in later)")
    if sample_kind not in SAMPLE_KINDS:
        raise AnnotationError(f"sample_kind must be one of {SAMPLE_KINDS}")
    if not _SHA.match(source_sha256):
        raise AnnotationError("source_sha256 must be a lowercase hex SHA-256")
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(ANNOTATION_COLUMNS)
        for i in sorted(set(frame_indices)):
            for lm in ALL_LANDMARKS:
                w.writerow([ANNOTATION_SCHEMA_VERSION, session_id, source_sha256, split, sample_kind, i, lm,
                            "", "", "", "", ""])  # fmt: skip
                n += 1
    return n


def read_review_index(path: str | Path) -> list[int]:
    with open(path, newline="") as f:
        return [int(r["frame_index"]) for r in csv.DictReader(f)]


def _num(raw: str, what: str, ln: int) -> float | None:
    if raw == "":
        return None
    try:
        v = float(raw)
    except ValueError as e:
        raise AnnotationError(f"line {ln}: {what} is not a number: {raw!r}") from e
    if not math.isfinite(v):
        raise AnnotationError(f"line {ln}: {what} is not finite: {raw!r}")
    return v


def read_annotations(path: str | Path) -> tuple[list[dict], int]:
    """Return (annotated rows, number of unannotated template rows ignored). Validates strictly.

    Rejects: wrong columns/schema version, unknown enums, non-finite coordinates, guessed coordinates for
    occluded points, missing annotator, duplicate (session, frame, landmark) keys, a session with
    several splits/sample kinds/hashes, and one source hash under several sessions.
    """
    rows, blank, seen = [], 0, set()
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != ANNOTATION_COLUMNS:
            raise AnnotationError(f"unexpected annotation columns: {rd.fieldnames}")
        for ln, r in enumerate(rd, start=2):
            if r["schema_version"] != ANNOTATION_SCHEMA_VERSION:
                raise AnnotationError(f"line {ln}: unsupported annotation schema_version {r['schema_version']!r}")
            if r["status"].strip() == "":
                blank += 1
                continue
            if r["status"] not in STATUS_VALUES:
                raise AnnotationError(f"line {ln}: status must be one of {STATUS_VALUES}")
            if r["landmark"] not in ALL_LANDMARKS:
                raise AnnotationError(f"line {ln}: unknown landmark {r['landmark']!r}")
            if r["split"] not in SPLITS:
                raise AnnotationError(f"line {ln}: split must be one of {SPLITS}")
            if r["sample_kind"] not in SAMPLE_KINDS:
                raise AnnotationError(f"line {ln}: sample_kind must be one of {SAMPLE_KINDS}")
            if not _SHA.match(r["source_sha256"]):
                raise AnnotationError(f"line {ln}: source_sha256 must be a lowercase hex SHA-256")
            if not r["session_id"].strip():
                raise AnnotationError(f"line {ln}: session_id is empty")
            if not r["annotator"].strip():
                raise AnnotationError(f"line {ln}: annotator is required (use a pseudonymous id)")
            try:
                frame = int(r["frame_index"])
            except ValueError as e:
                raise AnnotationError(f"line {ln}: frame_index: {e}") from e
            if frame < 0:
                raise AnnotationError(f"line {ln}: frame_index must be >= 0")
            x, y = _num(r["x_px"], "x_px", ln), _num(r["y_px"], "y_px", ln)
            if r["status"] == "visible" and (x is None or y is None):
                raise AnnotationError(f"line {ln}: visible landmark needs x_px and y_px")
            if r["status"] != "visible" and (x is not None or y is not None):
                raise AnnotationError(f"line {ln}: {r['status']} landmark must not have coordinates (do not guess)")
            key = (r["session_id"], frame, r["landmark"])
            if key in seen:
                raise AnnotationError(f"line {ln}: duplicate annotation key {key}")
            seen.add(key)
            rows.append({**r, "frame_index": frame, "x_px": x, "y_px": y})

    by_session: dict[str, dict[str, set]] = {}
    by_sha: dict[str, set] = {}
    for r in rows:
        d = by_session.setdefault(r["session_id"], {"split": set(), "sha": set()})
        d["split"].add(r["split"])
        d["sha"].add(r["source_sha256"])
        by_sha.setdefault(r["source_sha256"], set()).add(r["session_id"])
    for sid, d in by_session.items():
        if len(d["split"]) > 1:
            raise AnnotationError(f"session {sid!r} appears in several splits {sorted(d['split'])}: leakage")
        if len(d["sha"]) > 1:
            raise AnnotationError(f"session {sid!r} has several source hashes")
    for sha, sids in by_sha.items():
        if len(sids) > 1:
            raise AnnotationError(f"source clip {sha[:12]} is annotated under several sessions {sorted(sids)}")
    return rows, blank

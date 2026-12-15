"""Manual annotation template and reader (docs/VALIDATION.md, HS-001 evaluation)."""

from __future__ import annotations

import csv
from pathlib import Path

from hamstersense.schema import SCHEMA_VERSION

ANNOTATION_COLUMNS = [
    "schema_version", "session_id", "split", "frame_index", "landmark",
    "status", "x_px", "y_px", "annotator", "notes",
]  # fmt: skip
CORE_LANDMARKS = ("snout", "left_ear", "right_ear", "torso_center")
ANCHOR_LANDMARKS = ("tail_base",)  # used only as body-length anchor with snout
ALL_LANDMARKS = CORE_LANDMARKS + ANCHOR_LANDMARKS
STATUS_VALUES = ("visible", "occluded", "not_applicable")
SPLITS = ("tuning", "heldout")


def write_template(path: str | Path, session_id: str, frame_indices: list[int], split: str = "") -> int:
    """Write an empty template: one row per (frame, landmark); annotator fills status/x/y.

    Coordinates are pixels, origin top-left of the orientation-corrected frame (same as pose.csv).
    ``left``/``right`` refer to the ANIMAL's left/right. Mark occluded/not_applicable instead of guessing.
    """
    if split not in ("",) + SPLITS:
        raise ValueError(f"split must be one of {SPLITS} (or empty to fill in later)")
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(ANNOTATION_COLUMNS)
        for i in frame_indices:
            for lm in ALL_LANDMARKS:
                w.writerow([SCHEMA_VERSION, session_id, split, i, lm, "", "", "", "", ""])
                n += 1
    return n


def read_review_index(path: str | Path) -> list[int]:
    with open(path, newline="") as f:
        return [int(r["frame_index"]) for r in csv.DictReader(f)]


def read_annotations(path: str | Path) -> tuple[list[dict], int]:
    """Return (annotated rows, number of unannotated template rows ignored). Validates strictly."""
    rows, blank = [], 0
    with open(path, newline="") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != ANNOTATION_COLUMNS:
            raise ValueError(f"unexpected annotation columns: {rd.fieldnames}")
        for ln, r in enumerate(rd, start=2):
            if r["status"].strip() == "":
                blank += 1
                continue
            if r["status"] not in STATUS_VALUES:
                raise ValueError(f"line {ln}: status must be one of {STATUS_VALUES}")
            if r["landmark"] not in ALL_LANDMARKS:
                raise ValueError(f"line {ln}: unknown landmark {r['landmark']!r}")
            if r["split"] not in SPLITS:
                raise ValueError(f"line {ln}: split must be one of {SPLITS}")
            try:
                frame = int(r["frame_index"])
                x = float(r["x_px"]) if r["x_px"] != "" else None
                y = float(r["y_px"]) if r["y_px"] != "" else None
            except ValueError as e:
                raise ValueError(f"line {ln}: {e}") from e
            if r["status"] == "visible" and (x is None or y is None):
                raise ValueError(f"line {ln}: visible landmark needs x_px and y_px")
            if r["status"] != "visible" and (x is not None or y is not None):
                raise ValueError(f"line {ln}: {r['status']} landmark must not have coordinates (do not guess)")
            rows.append({**r, "frame_index": frame, "x_px": x, "y_px": y})
    return rows, blank

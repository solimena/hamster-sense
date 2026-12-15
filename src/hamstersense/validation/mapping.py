"""Annotation-landmark -> model-landmark mappings used ONLY by the evaluator.

Exports always keep native landmarks. A mapping counts as *confirmed* only when a human has recorded
sign-off in a mapping JSON file (see docs/LANDMARKS.md); the built-in DLC mapping is a PROPOSAL and can
never confirm itself, so a gate result is impossible until a person confirms the correspondence.
"""

from __future__ import annotations

import json
from pathlib import Path

from hamstersense.validation.annotations import ALL_LANDMARKS

MAPPINGS = {
    "synthetic": {
        "name": "synthetic",
        "status": "identity (synthetic test fixture)",
        "confirmed": True,
        "map": {k: k for k in ALL_LANDMARKS},
    },
    "dlc-topviewmouse": {
        "name": "dlc-topviewmouse",
        "status": "proposed_unconfirmed: the model card defines none of these keypoints and no human has "
                  "reviewed their anatomical correspondence for the dwarf hamster",
        "confirmed": False,
        "map": {
            "snout": "nose",
            "left_ear_base": "left_ear",
            "right_ear_base": "right_ear",
            "torso_center": "mouse_center",
            "tail_base": "tail_base",
        },
    },
}


def load_mapping(name_or_path: str) -> dict:
    if name_or_path in MAPPINGS:
        return MAPPINGS[name_or_path]
    p = Path(name_or_path)
    if not p.is_file():
        raise ValueError(f"unknown mapping {name_or_path!r}: use {sorted(MAPPINGS)} or a mapping JSON file")
    d = json.loads(p.read_text())
    if set(d.get("map", {})) != set(ALL_LANDMARKS) or not all(isinstance(v, str) and v for v in d["map"].values()):
        raise ValueError(f"mapping file must map exactly {list(ALL_LANDMARKS)} to native landmark names")
    if not isinstance(d.get("confirmed"), bool):
        raise ValueError("mapping file needs boolean 'confirmed'")
    if d["confirmed"]:
        for k in ("confirmed_by", "confirmed_on", "definitions_doc"):
            if not str(d.get(k, "")).strip():
                raise ValueError(f"confirmed mapping needs non-empty {k!r} (sign-off record)")
    return {"name": d.get("name", p.stem), "status": d.get("status", "user mapping file"), **d}

"""Generate the self-contained HTML annotation tool for the exported independent frames."""

from __future__ import annotations

import base64
import json

import cv2
import numpy as np
from importlib import resources
from pathlib import Path

from hamstersense.annotate.definitions import DEFINITIONS, INSTRUCTIONS, ROLES, STATUS
from hamstersense.annotate.frames import read_manifest
from hamstersense.schema import ANNOTATION_SCHEMA_VERSION
from hamstersense.validation.annotations import ALL_LANDMARKS, ANNOTATION_COLUMNS


def _embed_png(path: Path, max_width: int | None) -> bytes:
    raw = path.read_bytes()
    if max_width is None:
        return raw
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None or img.shape[1] <= max_width:
        return raw
    h = round(img.shape[0] * max_width / img.shape[1])
    ok, buf = cv2.imencode(".png", cv2.resize(img, (max_width, h), interpolation=cv2.INTER_AREA))
    return buf.tobytes() if ok else raw


def tool_config(manifest: dict, frames_dir: str | Path | None = None, max_embed_width: int | None = None) -> dict:
    frames = []
    for f in manifest["frames"]:
        entry = {"frame_index": f["frame_index"], "width": manifest["width_px"], "height": manifest["height_px"]}
        if frames_dir is not None:
            png = _embed_png(Path(frames_dir) / f["file"], max_embed_width)
            entry["data"] = "data:image/png;base64," + base64.b64encode(png).decode()
        frames.append(entry)
    return {
        "schema_version": ANNOTATION_SCHEMA_VERSION,
        "session_id": manifest["session_id"],
        "source_sha256": manifest["source_sha256"],
        "columns": list(ANNOTATION_COLUMNS),
        "status": list(STATUS),
        "landmarks": [{"name": lm, "definition": DEFINITIONS[lm], "role": ROLES[lm]} for lm in ALL_LANDMARKS],
        "instructions": list(INSTRUCTIONS),
        "frames": frames,
    }


def build_annotation_tool(frames_dir: str | Path, out_html: str | Path, max_embed_width: int | None = 1600) -> Path:
    """Write a single offline HTML file embedding the frames. It contains no predictions and no external resources.

    Frames wider than ``max_embed_width`` are downscaled for display only (None = embed the raw PNG); clicks are
    always converted to NATIVE pixel coordinates, and the exported PNG files stay untouched.
    """
    manifest = read_manifest(frames_dir)  # verifies every PNG against its recorded hash
    cfg = tool_config(manifest, frames_dir, max_embed_width)
    payload = json.dumps(cfg).replace("<", "\\u003c")  # keep the JSON safe inside a <script> element
    html = resources.files("hamstersense.annotate").joinpath("tool_template.html").read_text(encoding="utf-8")
    out = Path(out_html)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html.replace("__HS_CONFIG__", payload), encoding="utf-8")
    return out

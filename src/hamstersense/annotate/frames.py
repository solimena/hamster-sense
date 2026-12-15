"""Export the predeclared independent sample as raw PNG frames (no model output involved)."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import cv2

from hamstersense.io.video import VideoReader
from hamstersense.validation.sampling import read_sample

MANIFEST = "manifest.json"


def frame_filename(source_sha256: str, frame_index: int) -> str:
    return f"frame_{source_sha256[:12]}_{frame_index:06d}.png"


def export_independent_frames(
    video_path: str | Path, sample_path: str | Path, out_dir: str | Path, overwrite: bool = False
) -> dict:
    """Write every declared sample frame as a raw decoded PNG plus ``manifest.json``.

    Frames come from the same decoder as the pipeline (same pixels and coordinate frame). The manifest binds each
    PNG to the source SHA-256, session id and frame index. Previously exported files are refused (or replaced with
    ``overwrite``), so stale frames from another clip cannot linger.
    """
    video = VideoReader(video_path)
    sample = read_sample(sample_path)
    if sample["source_sha256"] != video.sha256:
        raise ValueError("declared sample belongs to a different source clip (SHA-256 differs)")
    if sample["n_frames_total"] != video.info.frame_count_decoded:
        raise ValueError("declared sample frame count differs from the decoded video")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        if not overwrite:
            raise FileExistsError(f"{out} is not empty; pass overwrite=True to replace stale frames")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = set(sample["frame_indices"])
    entries = {}
    for fr in video.frames():
        if fr.index not in wanted:
            continue
        name = frame_filename(video.sha256, fr.index)
        if not cv2.imwrite(str(out / name), fr.image):
            raise RuntimeError(f"could not write {name}")
        entries[fr.index] = {"frame_index": fr.index, "file": name, "timestamp_s": fr.timestamp_s,
                             "png_sha256": hashlib.sha256((out / name).read_bytes()).hexdigest()}  # fmt: skip
        if len(entries) == len(wanted):
            break
    missing = sorted(wanted - set(entries))
    if missing:
        raise RuntimeError(f"could not decode declared frames {missing[:10]}")
    manifest = {
        "schema_version": "1.0",
        "kind": "independent_frames",
        "session_id": sample["session_id"],
        "source_sha256": video.sha256,
        "n_frames_total": sample["n_frames_total"],
        "width_px": video.info.width,
        "height_px": video.info.height,
        "coordinate_origin": "top-left of the decoded, orientation-corrected frame (identical to pose.csv)",
        "sample": {k: sample[k] for k in ("method", "seed", "n", "created_utc")},
        "frames": [entries[i] for i in sorted(entries)],
        "note": "raw frames only; no model predictions are involved in this export",
        "exported_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def read_manifest(frames_dir: str | Path) -> dict:
    d = json.loads((Path(frames_dir) / MANIFEST).read_text())
    if d.get("kind") != "independent_frames" or d.get("schema_version") != "1.0":
        raise ValueError("not an independent_frames manifest of schema 1.0")
    for f in d["frames"]:
        p = Path(frames_dir) / f["file"]
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != f["png_sha256"]:
            raise ValueError(f"{f['file']}: missing or modified since export")
    return d

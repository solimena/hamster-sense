"""ZIP export of a finished analysis. The original video is excluded unless explicitly requested."""

from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from hamstersense.dashboard import data as D

README = """HamsterSense analysis bundle
============================
Research prototype; not a diagnostic tool. Contains derived measurements, not the original video
(unless it was explicitly included, see MANIFEST.json "original_video_included").

analysis/            pose.csv, quality_frames.csv, quality_summary.json, metadata.json, annotated.mp4 (if present),
                     review_frames/ (model-informed review frames: biased by design, never part of the evaluation)
reports/             HTML report(s) if created
independent_frames/  raw PNGs of the predeclared independent sample, manifest.json, annotation_tool.html and the sample file
                     (no model predictions: annotate these BEFORE looking at any predicted keypoints)
MANIFEST.json        SHA-256 of every file, provenance summary and privacy notes
Annotated frames or reports may reveal the animal and its surroundings: share only what you are permitted to share.
"""


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def build_bundle(run: D.RunData, out_zip: str | Path, report_paths=(), independent_dir: str | Path | None = None, sample_path: str | Path | None = None,
                 extra_files: dict[str, Path] | None = None, original_video: str | Path | None = None, include_review_frames: bool = True) -> Path:  # fmt: skip
    """Write a ZIP; every entry is hashed in MANIFEST.json. `original_video` is only added if passed explicitly."""
    entries: dict[str, Path] = {}
    for p in sorted(run.run_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(run.run_dir)
        if rel.parts[0] == "review_frames" and not include_review_frames:
            continue
        entries[f"analysis/{rel.as_posix()}"] = p
    for rp in report_paths:
        entries[f"reports/{Path(rp).name}"] = Path(rp)
    if independent_dir is not None and Path(independent_dir).is_dir():
        for p in sorted(Path(independent_dir).rglob("*")):
            if p.is_file():
                entries[f"independent_frames/{p.relative_to(independent_dir).as_posix()}"] = p
    if sample_path is not None:
        entries[f"independent_frames/{Path(sample_path).name}"] = Path(sample_path)
    for k, p in (extra_files or {}).items():
        entries[k] = Path(p)
    if original_video is not None:
        entries[f"original_video/{Path(original_video).name}"] = Path(original_video)
    for k, p in entries.items():
        if not p.is_file():
            raise FileNotFoundError(f"{k}: {p} does not exist")
    manifest = {"kind": "hamstersense_bundle", "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "session_id": run.session_id, "source_sha256": run.metadata["source"]["sha256"],
                "original_video_included": original_video is not None,
                "model": {k: run.metadata["model"].get(k) for k in ("model_id", "revision", "is_scientific_inference")},
                "software": run.metadata["software"], "scientific_validation_claimed": False,
                "evaluation_status": D.evaluation_view(run)["status"],
                "files": {k: {"sha256": _sha(p), "bytes": p.stat().st_size} for k, p in sorted(entries.items())}}  # fmt: skip
    out = Path(out_zip)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", README)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True))
        for k, p in sorted(entries.items()):
            z.write(p, k)
    return out

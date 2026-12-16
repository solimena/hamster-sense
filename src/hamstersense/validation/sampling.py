"""Predeclared, model-independent evaluation sample (reviewer item: avoid model-selected frames).

The sample is drawn from the clip's frame count only (one random frame in each of n equal-length
segments, seeded), so it never looks at model output. Generate it BEFORE running inference and keep the
JSON: the evaluator checks that annotations match it and that it predates the pose run.
Difficult-frame review (model-informed) is a separate, separately reported sample.
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from hamstersense.io.video import VideoReader
from hamstersense.schema import SAMPLE_SCHEMA_VERSION

METHOD = "stratified_random_one_per_segment"
_SHA = re.compile(r"^[0-9a-f]{64}$")


def draw_frames(n_frames: int, n: int, seed: int) -> list[int]:
    if n <= 0 or n > n_frames:
        raise ValueError(f"n must be within 1..{n_frames}")
    rng = np.random.default_rng(seed)
    out = []
    for seg in np.array_split(np.arange(n_frames), n):
        out.append(int(seg[rng.integers(len(seg))]))
    return out


def declare_sample(video: VideoReader, session_id: str | None, n: int, seed: int) -> dict:
    n_frames = video.info.frame_count_decoded
    return {
        "schema_version": SAMPLE_SCHEMA_VERSION,
        "kind": "independent_declared_sample",
        "session_id": session_id or f"session-{video.sha256[:12]}",
        "source_sha256": video.sha256,
        "n_frames_total": n_frames,
        "method": METHOD,
        "seed": seed,
        "n": n,
        "frame_indices": draw_frames(n_frames, n, seed),
        "model_independent": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "note": "drawn from frame count only; generate before inference; keep with the annotations",
    }


def read_sample(path: str | Path) -> dict:
    d = json.loads(Path(path).read_text())
    if d.get("schema_version") != SAMPLE_SCHEMA_VERSION or d.get("kind") != "independent_declared_sample":
        raise ValueError(f"{Path(path).name}: not a declared sample of schema {SAMPLE_SCHEMA_VERSION}")
    if not _SHA.match(str(d.get("source_sha256", ""))):
        raise ValueError(f"{Path(path).name}: invalid source_sha256")
    fr = d.get("frame_indices")
    if not isinstance(fr, list) or not fr or len(set(fr)) != len(fr) or not all(isinstance(i, int) and 0 <= i < d["n_frames_total"] for i in fr):
        raise ValueError(f"{Path(path).name}: invalid or duplicate frame_indices")
    if d.get("model_independent") is not True:
        raise ValueError(f"{Path(path).name}: sample is not marked model-independent")
    datetime.fromisoformat(d["created_utc"])
    return d

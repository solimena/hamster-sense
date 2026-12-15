"""Test-only builders for evaluator scenarios.

Everything here is FABRICATED test input with known answers. It verifies evaluator logic only and
must never be presented as a model result or annotation of any animal.
"""

import csv
import hashlib
import json
from pathlib import Path

from hamstersense.pose.protocol import FramePrediction, ModelInfo, RawKeypoint
from hamstersense.report.exports import build_pose_rows, write_pose_csv
from hamstersense.schema import ANNOTATION_SCHEMA_VERSION
from hamstersense.validation.annotations import ALL_LANDMARKS, ANNOTATION_COLUMNS

W, H = 320, 240
GT = {"snout": (100, 100), "left_ear_base": (90, 110), "right_ear_base": (110, 110), "torso_center": (100, 130),
      "tail_base": (100, 160)}  # body length snout->tail_base = 60 px  # fmt: skip
MODEL = ModelInfo("test-model", "tests", ALL_LANDMARKS, None, "n/a", True)


def sha_of(sid: str) -> str:
    return hashlib.sha256(sid.encode()).hexdigest()


def write_mapping(tmp: Path, confirmed=True) -> str:
    d = {"name": "identity-test", "confirmed": confirmed, "map": {k: k for k in ALL_LANDMARKS}}
    if confirmed:
        d.update(confirmed_by="tester", confirmed_on="2026-01-01", definitions_doc="docs/LANDMARKS.md")
    p = tmp / f"mapping_{confirmed}.json"
    p.write_text(json.dumps(d))
    return str(p)


def build(tmp: Path, sessions: dict, scientific=True, model_id="test-model"):
    """sessions: {sid: dict(split, frames, err_px, conf, dropped=set(), kind='independent',
    tail_visible=True|set(frames where tail is annotated), sha=None, sample=True,
    sample_created='2026-01-01T00:00:00+00:00')}"""
    ann_rows, poses, samples = [], [], []
    model = ModelInfo(model_id, "tests", ALL_LANDMARKS, None, "n/a", scientific)
    for sid, c in sessions.items():
        d = tmp / sid
        d.mkdir(parents=True, exist_ok=True)
        sha = c.get("sha") or sha_of(sid)
        n = c["frames"]
        preds = []
        for f in range(n):
            kps = {}
            for lm, (x, y) in GT.items():
                if f in c.get("dropped", ()):
                    kps[lm] = RawKeypoint(None, None, None)
                else:
                    kps[lm] = RawKeypoint(x + c["err_px"], y, c["conf"])
                tail_ok = lm != "tail_base" or c.get("tail_visible", True) is True or f in c["tail_visible"]
                status = "visible" if tail_ok else "occluded"
                ann_rows.append([ANNOTATION_SCHEMA_VERSION, sid, sha, c["split"], c.get("kind", "independent"), f, lm,
                                 status, x if status == "visible" else "", y if status == "visible" else "",
                                 "annotator1", ""])  # fmt: skip
            preds.append(FramePrediction(f, True, kps))
        rows = build_pose_rows(sid, [i / 30 for i in range(n)], preds, model, "top_down_fixed", 0.5, (W, H))
        write_pose_csv(d / "pose.csv", rows)
        (d / "metadata.json").write_text(json.dumps({
            "schema_version": "1.0", "session_id": sid, "source": {"sha256": sha},
            "video": {"width_px": W, "height_px": H, "frame_count_decoded": n},
            "model": {"model_id": model_id, "is_scientific_inference": scientific,
                      "native_landmarks": list(ALL_LANDMARKS)},
            "processing": {"started_utc": "2026-01-02T00:00:00+00:00"}}))  # fmt: skip
        poses.append(d / "pose.csv")
        if c.get("sample", True) and c.get("kind", "independent") == "independent":
            sp = d / "sample.json"
            sp.write_text(json.dumps({
                "schema_version": "1.0", "kind": "independent_declared_sample", "session_id": sid,
                "source_sha256": sha, "n_frames_total": n, "method": "stratified_random_one_per_segment",
                "seed": 1, "n": n, "frame_indices": list(range(n)), "model_independent": True,
                "created_utc": c.get("sample_created", "2026-01-01T00:00:00+00:00")}))  # fmt: skip
            samples.append(sp)
    a = tmp / "ann.csv"
    with open(a, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ANNOTATION_COLUMNS)
        w.writerows(ann_rows)
    return a, poses, samples


def three_clips(tmp, held=None, tune=None):
    held = {**dict(split="heldout", frames=20, err_px=2, conf=0.9), **(held or {})}
    tune = {**dict(frames=20, err_px=1, conf=0.9), **(tune or {})}
    return build(tmp, {"t1": dict(split="tuning", **tune), "t2": dict(split="tuning", **tune), "h1": held})

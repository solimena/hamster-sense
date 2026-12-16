"""Detection-first orchestration: propose the animal (detector) or ask for a tap, track it, classify every frame, keep provenance."""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np

from .backends.base import BackendInfo
from .rules import classify
from .types import COORDINATE_SYSTEM, Detection, Observation, Prompt, TrackingConfig, TrackResult, TrackState

QUERIES = ("a hamster", "a small rodent")
N_PROBE_FRAMES = 7
STATE_COLORS = {"tracked": (80, 140, 60), "uncertain": (60, 170, 230), "occluded": (200, 130, 60), "out_of_frame": (170, 120, 170), "lost": (60, 60, 200),
                "absent": (170, 170, 170), "not_selected": (120, 120, 120)}  # BGR


def iou(a, b) -> float:
    ix0, iy0, ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def probe_indices(n: int, k: int = N_PROBE_FRAMES) -> list[int]:
    if n <= k:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / (k - 1))) for i in range(k)})


def _plausible(d: Detection, w: int, h: int, cfg: TrackingConfig) -> bool:
    f = d.area / float(w * h)
    return d.score >= cfg.min_score and cfg.min_area_frac <= f <= cfg.max_area_frac


def cluster_detections(per_frame: dict[int, list[Detection]], w: int, h: int, cfg: TrackingConfig, iou_min: float = 0.3) -> list[dict]:
    """Group plausible detections that overlap across probe frames. A cluster = a candidate 'animal'; support = number of probe frames it appears in."""
    clusters: list[dict] = []
    for fi in sorted(per_frame):
        for d in per_frame[fi]:
            if not _plausible(d, w, h, cfg):
                continue
            for c in clusters:
                if iou(c["box"], d.box) >= iou_min or (fi not in c["frames"] and math.hypot((c["box"][0] + c["box"][2] - d.box[0] - d.box[2]) / 2,
                                                                                           (c["box"][1] + c["box"][3] - d.box[1] - d.box[3]) / 2) < 0.15 * max(w, h) and iou(c["box"], d.box) > 0):
                    if fi not in c["frames"]:
                        c["frames"][fi] = d
                    break
            else:
                clusters.append({"box": d.box, "frames": {fi: d}})
    for c in clusters:
        best = max(c["frames"].values(), key=lambda d: d.score)
        c["support"] = len(c["frames"])
        c["mean_score"] = float(np.mean([d.score for d in c["frames"].values()]))
        c["first_frame"] = min(c["frames"])
        c["best"] = best
        c["box"] = c["frames"][c["first_frame"]].box
    return sorted(clusters, key=lambda c: (-c["support"], -c["mean_score"]))


def propose(video, detector, cfg: TrackingConfig, queries=QUERIES) -> tuple[list[Detection], Prompt | None, list[str]]:
    """Run the detector on a few frames. Auto-select ONLY when exactly one candidate is supported by at least two probe frames; otherwise ask the owner."""
    w, h = video.info.width, video.info.height
    idx = probe_indices(video.info.frame_count_decoded)
    notes: list[str] = []
    per: dict[int, list[Detection]] = {}
    if hasattr(detector, "detect_video"):
        per = detector.detect_video(video, idx)
    else:
        want = set(idx)
        for fr in video.frames():
            if fr.index in want:
                if hasattr(detector, "at"):
                    detector.at(fr.index)
                per[fr.index] = detector.detect(fr.image, queries)
            if fr.index >= idx[-1]:
                break
    clusters = cluster_detections(per, w, h, cfg)
    cands = [c["best"] for c in clusters]
    strong = [c for c in clusters if c["support"] >= 2]
    if not clusters:
        notes.append("detector_found_no_candidate")
        return [], None, notes
    if len(strong) == 1 and len(clusters) == 1:
        c = strong[0]
        notes.append(f"auto_selected: one candidate seen in {c['support']} of {len(idx)} probe frames")
        return cands, Prompt(c["first_frame"], box=c["box"], source="detector"), notes
    notes.append(f"ambiguous: {len(clusters)} candidates ({len(strong)} seen in 2+ probe frames); the owner must choose")
    return cands, None, notes


def prompt_from_candidate(det_index: int, candidates: list[Detection], frame_index: int) -> Prompt:
    return Prompt(frame_index, box=candidates[det_index].box, source="user_tap")


def grid_cells(w: int, h: int, rows: int = 3, cols: int = 3) -> list[tuple[float, float, float, float]]:
    return [(c * w / cols, r * h / rows, (c + 1) * w / cols, (r + 1) * h / rows) for r in range(rows) for c in range(cols)]


def prompt_from_cell(cell: int, w: int, h: int, frame_index: int, rows: int = 3, cols: int = 3) -> Prompt:
    """One tap on a numbered grid cell: a point prompt at the cell centre (the tracker segments whatever is there)."""
    x0, y0, x1, y1 = grid_cells(w, h, rows, cols)[cell]
    return Prompt(frame_index, point=((x0 + x1) / 2, (y0 + y1) / 2), source="user_cell")


def track_video(video, tracker, detector=None, prompts: list[Prompt] | None = None, cfg: TrackingConfig | None = None,
                queries=QUERIES) -> TrackResult:
    """Identify (unless prompts are given), track, classify. Never raises for 'animal not found': that is a result (needs_selection / ABSENT)."""
    cfg = cfg or TrackingConfig()
    t0 = time.perf_counter()
    n, w, h = video.info.frame_count_decoded, video.info.width, video.info.height
    ts = list(video.info.timestamps_s)
    notes: list[str] = []
    candidates: list[Detection] = []
    t_det = 0.0
    if not prompts:
        if detector is None:
            notes.append("no detector and no prompt: the animal must be selected")
            prompts = []
        else:
            td = time.perf_counter()
            candidates, auto, dn = propose(video, detector, cfg, queries)
            t_det = time.perf_counter() - td
            notes += dn
            prompts = [auto] if auto is not None else []
    prompts = sorted(prompts, key=lambda p: p.frame_index)
    frames = []
    t_trk = 0.0
    if not prompts:
        frames = classify({}, ts, (w, h), cfg, 0, n, selected=False)
    else:
        if prompts[0].frame_index > 0:
            frames += classify({}, ts, (w, h), cfg, 0, prompts[0].frame_index, selected=False)
        for k, p in enumerate(prompts):
            end = prompts[k + 1].frame_index if k + 1 < len(prompts) else n
            obs: dict[int, Observation] = {}
            tt = time.perf_counter()
            for o in tracker.track(video, p, end):
                obs[o.frame_index] = o
            t_trk += time.perf_counter() - tt
            frames += classify(obs, ts, (w, h), cfg, p.frame_index, end, selected=True)
    prov = {"source_sha256": getattr(video, "sha256", None), "frame_size_px": [w, h], "n_frames": n, "coordinate_system": COORDINATE_SYSTEM,
            "timing_source": getattr(video.info, "timing_source", "unrecorded"), "original_frames_modified": False,
            "note": "all boxes, centroids and masks are in original decoded-frame pixels; any resized processing copy is recorded in backend.processing_transform"}
    backend = {"tracker": tracker.info().to_dict(), "detector": detector.info().to_dict() if detector is not None else None}
    res = TrackResult(frames, prompts, prov, backend, cfg, {"detect_s": round(t_det, 3), "track_s": round(t_trk, 3), "total_s": round(time.perf_counter() - t0, 3),
                                                            "note": "wall-clock seconds on this runtime; includes model load on first use"},
                      needs_selection=not prompts, candidates=candidates, notes=notes)
    return res


# ---------------------------------------------------------------- persistence + original-frame preservation
def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".incoming-{os.getpid()}-{path.name}"
    tmp.write_bytes(data)
    os.replace(tmp, path)


def key_frame_indices(res: TrackResult, limit: int = 12) -> list[int]:
    """Original frames worth keeping: prompt frames and the first frame of every run of a non-TRACKED state."""
    keep = [p.frame_index for p in res.prompts]
    prev = None
    for f in res.frames:
        if f.state != prev and f.state not in (TrackState.TRACKED,):
            keep.append(f.frame_index)
        prev = f.state
    keep = sorted(set(keep))
    return keep[:limit]


def write_result(res: TrackResult, out_dir: Path | str, video=None) -> dict:
    """tracking.json (masks RLE, original coordinates), timeline.png, and lossless PNG copies of the key ORIGINAL frames with a SHA-256 manifest."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    if video is not None:
        want = set(key_frame_indices(res))
        for fr in video.frames():
            if fr.index in want:
                ok, buf = cv2.imencode(".png", fr.image)
                if ok:
                    name = f"frames/frame_{fr.index:06d}.png"
                    _atomic(out / name, buf.tobytes())
                    manifest.append({"frame_index": fr.index, "file": name, "sha256": hashlib.sha256(buf.tobytes()).hexdigest(), "lossless": True,
                                     "size_px": [int(fr.image.shape[1]), int(fr.image.shape[0])]})
            if fr.index >= max(want, default=-1):
                break
    d = res.to_dict(include_masks=True)
    d["key_frames"] = manifest
    _atomic(out / "tracking.json", json.dumps(d, separators=(",", ":")).encode())
    n = len(res.frames)
    strip = np.zeros((24, max(1, n), 3), np.uint8)
    for i, f in enumerate(res.frames):
        strip[:, i] = STATE_COLORS[f.state.value]
    ok, buf = cv2.imencode(".png", cv2.resize(strip, (min(900, max(300, n * 2)), 40), interpolation=cv2.INTER_NEAREST))
    if ok:
        _atomic(out / "timeline.png", buf.tobytes())
    return {"dir": str(out), "key_frames": manifest}

"""Runs candidates over (video, annotation) pairs and writes results. Candidates that cannot run are reported NOT_RUN with the reason; nothing is invented."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

from hamstersense.tracking import Prompt, TrackingConfig
from hamstersense.tracking.backends.base import BackendUnavailable
from hamstersense.tracking.pipeline import track_video

from .annotations import Annotation
from .metrics import aggregate, evaluate_track

PROTOCOL = {"prompt_modes": {"auto": "detector proposes; auto-selected only if unambiguous (else counted as needs_selection)",
                            "tap": "prompt = the first annotated present box (simulates a correct owner tap; an UPPER BOUND for the fallback path)"}}


def _gpu() -> dict:
    try:
        import torch
        if torch.cuda.is_available():
            return {"device": torch.cuda.get_device_name(0), "peak_allocated_mb_supported": True}
    except Exception:  # noqa: BLE001
        pass
    return {"device": "cpu or no torch", "peak_allocated_mb_supported": False}


def _reset_peak():
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def _peak_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    except Exception:  # noqa: BLE001
        pass
    return None  # not measured (no CUDA); never estimated


def run_candidate(candidate_id: str, make_backends, items: list[tuple[str, object, Annotation]], mode: str = "auto", cfg: TrackingConfig | None = None) -> dict:
    """``make_backends()`` -> (detector|None, tracker). ``items`` = [(name, video, annotation)]."""
    out = {"candidate": candidate_id, "mode": mode, "status": "RUN", "videos": []}
    try:
        det, trk = make_backends()
    except BackendUnavailable as ex:
        return {"candidate": candidate_id, "mode": mode, "status": "NOT_RUN", "reason": str(ex), "videos": []}
    out["backends"] = {"detector": det.info().to_dict() if det is not None else None, "tracker": trk.info().to_dict()}
    for name, video, ann in items:
        _reset_peak()
        t0 = time.perf_counter()
        prompts = None
        if mode == "tap":
            first = ann.present_frames
            if not first:
                out["videos"].append({"video": name, "status": "SKIPPED", "reason": "no present frame to tap"})
                continue
            prompts = [Prompt(first[0], box=tuple(ann.frames[first[0]]["box"]), source="user_tap")]
        try:
            res = track_video(video, trk, det if mode == "auto" else None, prompts, cfg)
        except BackendUnavailable as ex:
            return {"candidate": candidate_id, "mode": mode, "status": "NOT_RUN", "reason": str(ex), "videos": out["videos"]}
        n = max(1, len(res.frames))
        m = evaluate_track(res, ann)
        m.update({"video": name, "tags": ann.tags, "seconds_total": round(time.perf_counter() - t0, 2), "seconds_per_frame": round(res.timings["total_s"] / n, 4),
                  "gpu_peak_allocated_mb": _peak_mb(), "backend_notes": res.notes})
        out["videos"].append(m)
    out["aggregate"] = aggregate([v for v in out["videos"] if "tp" in v]) if any("tp" in v for v in out["videos"]) else None
    return out


def run_comparison(runs: list[dict]) -> dict:
    return {"schema": "hamstersense.detection_eval/1", "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "environment": {"python": platform.python_version(), "platform": platform.platform(), **_gpu()}, "protocol": PROTOCOL, "runs": runs,
            "production_engine": "NOT SELECTED: a selection requires results from real hamster recordings with independent annotations"}


def write_report(comparison: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(comparison, indent=1))
    L = ["# Identification and tracking comparison", "", f"Created {comparison['created_utc']} on {comparison['environment'].get('device')}.", "",
         "**Research evaluation, not clinical validation.** Numbers below describe only the listed recordings and annotations.", "",
         "| candidate | mode | status | videos | precision | recall | mean mask IoU (vs box if no mask annotated) | wrong-object frames | lost events | s/frame (max) | GPU peak MB (max) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda v: "n/a" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))  # noqa: E731
    for r in comparison["runs"]:
        if r["status"] != "RUN" or not r.get("aggregate"):
            L.append(f"| {r['candidate']} | {r['mode']} | NOT RUN: {r.get('reason', '')} | 0 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |")
            continue
        a, vs = r["aggregate"], [v for v in r["videos"] if "tp" in v]
        spf = max(v["seconds_per_frame"] for v in vs)
        gp = [v["gpu_peak_allocated_mb"] for v in vs if v["gpu_peak_allocated_mb"] is not None]
        L.append(f"| {r['candidate']} | {r['mode']} | RUN | {a['n_videos']} | {f(a['precision'])} | {f(a['recall'])} | {f(a['mean_mask_iou_over_videos'])} | "
                 f"{a['wrong_object_frames']} | {a['lost_events']} | {spf} | {f(max(gp) if gp else None)} |")
    L += ["", "Per-scenario results are in `results.json` (`tags`: view, coat, background, motion, animal).", "",
          "Definitions: predicted present = state `tracked`; match = box IoU >= 0.5; wrong object = tracked box with IoU < 0.1 against the annotated animal; GPU peak = `torch.cuda.max_memory_allocated` (n/a without CUDA).", "",
          f"**Production engine:** {comparison['production_engine']}"]
    p = out / "REPORT.md"
    p.write_text("\n".join(L) + "\n")
    return p


def run_directory(data_dir: str | Path, out_dir: str | Path, candidate_ids: list[str] | None = None, modes: tuple[str, ...] = ("auto", "tap"), device: str | None = None) -> Path:
    """Evaluate every available candidate on ``<name>.mp4|mov|...`` + ``<name>.json`` (annotation) pairs found in ``data_dir``. Videos are only read, never copied or sent."""
    from hamstersense.io.video import SUPPORTED_EXTENSIONS, VideoReader
    from hamstersense.tracking import registry as R

    from .annotations import load_annotation
    items = []
    problems = []
    for v in sorted(Path(data_dir).iterdir()):
        a = v.with_suffix(".json")
        if v.suffix.lower() in SUPPORTED_EXTENSIONS and a.is_file():
            try:
                reader = VideoReader(v)
                ann = load_annotation(a, list(reader.info.timestamps_s))
                if tuple(ann.frame_size) != (reader.info.width, reader.info.height):
                    raise ValueError(f"annotation frame size {ann.frame_size} differs from the decoded video {(reader.info.width, reader.info.height)} (rotation/orientation?)")
                if ann.video_sha256 and ann.video_sha256 != reader.sha256:
                    raise ValueError("annotation video_sha256 does not match this video")
                items.append((v.stem, reader, ann))
            except Exception as ex:  # noqa: BLE001 - reported, never silently skipped
                problems.append({"video": v.name, "problem": f"{type(ex).__name__}: {ex}"})
    runs = []
    for c in R.CANDIDATES:
        if candidate_ids and c.id not in candidate_ids:
            continue
        for mode in modes:
            if c.tracker is None:  # listed for licence information only, not integrated
                continue
            if mode == "auto" and c.detector is None:
                continue
            if mode == "tap" and c.detector not in (None, "motion_mog2"):
                continue  # the tap path does not use the detector: one 'tap + tracker' row per tracker is enough
            if not items:
                runs.append({"candidate": c.id, "mode": mode, "status": "NOT_RUN", "reason": "no annotated videos supplied", "videos": []})
                continue
            runs.append(run_candidate(c.id, lambda c=c: R.make_backends(c.id, device), items, mode))
    comp = run_comparison(runs)
    comp["input_problems"] = problems
    comp["candidates"] = [{"id": c.id, "label": c.label, "licence": c.licence, "licence_checked": R.LICENCE_CHECKED, "notes": c.notes} for c in R.CANDIDATES]
    return write_report(comp, out_dir)

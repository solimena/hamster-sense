"""Annotated video and manual review frames."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from hamstersense.io.video import VideoReader


def select_review_frames(rows: list[dict], n_frames: int, n: int = 20, exclude: frozenset | set = frozenset(), threshold: float | None = None, view_supported: bool = True) -> dict[int, str]:
    """Deterministically pick frames for manual review, spanning difficult, motion, rest, spread.

    Selection uses raw prediction geometry only. 'low_displacement' is a pixel statistic and
    is NOT evidence of rest or inactivity. Frames in ``exclude`` (the predeclared independent
    evaluation sample) are never selected, keeping the two review kinds strictly separate.
    """
    cov = [0.0] * n_frames
    tot = [0] * n_frames
    pos: dict[int, dict[str, tuple[float, float]]] = {}
    for r in rows:
        i = r["frame_index"]
        tot[i] += 1
        # "usable" is judged on the raw prediction, not on view eligibility, so an unsupported camera view does not turn every frame into
        # a "difficult" one. Without a threshold (old callers) it falls back to the valid flag.
        usable = r["valid"] if threshold is None else (r["x_px"] is not None and r["confidence"] is not None and r["confidence"] >= threshold)
        if usable:
            cov[i] += 1
            pos.setdefault(i, {})[r["landmark"]] = (r["x_px"], r["y_px"])
    cov = [c / t if t else 0.0 for c, t in zip(cov, tot)]
    disp: dict[int, float] = {}
    for i in range(1, n_frames):
        cur, prev = pos.get(i, {}), pos.get(i - 1, {})
        d = [math.dist(cur[lm], prev[lm]) for lm in cur if lm in prev]
        if d:
            disp[i] = float(np.mean(d))
    quarter = max(1, n // 4)
    chosen: dict[int, str] = {}

    def add(idx: list[int], reason: str):
        for i in idx:
            if len(chosen) < n and i not in chosen and i not in exclude:
                chosen[i] = reason

    add(sorted(range(n_frames), key=lambda i: (cov[i], i))[:quarter], "difficult_low_valid_coverage" if (threshold is None or view_supported) else "difficult_low_raw_confidence_coverage")
    add(sorted(disp, key=lambda i: (-disp[i], i))[:quarter], "high_pixel_displacement")
    add(sorted(disp, key=lambda i: (disp[i], i))[:quarter], "low_pixel_displacement_not_proof_of_rest")
    spread = np.linspace(0, n_frames - 1, num=min(n, n_frames), dtype=int).tolist()
    add(spread, "evenly_spaced")
    add([i for i in range(n_frames)], "evenly_spaced_fill")  # only used if exclusions left gaps
    return dict(sorted(chosen.items()))


def select_best_frame(rows: list[dict], n_frames: int, exclude: frozenset | set = frozenset(), threshold: float = 0.5) -> dict | None:
    """The frame whose raw prediction looks strongest: most landmarks at/above ``threshold``, then most raw landmarks, then highest mean raw
    confidence, then the earliest frame. Frames of the independent sample are never chosen (their predictions stay hidden).

    This is a presentation choice made from model confidence, so it is biased towards what the model likes: it says nothing about accuracy.
    Works for any camera view (raw values, not the valid flag). Returns None if no frame has a raw keypoint.
    """
    stats: dict[int, list[float]] = {}
    for r in rows:
        if r["x_px"] is None or r["confidence"] is None or r["frame_index"] in exclude:
            continue
        st = stats.setdefault(r["frame_index"], [0, 0, 0.0])
        st[0] += 1 if r["confidence"] >= threshold else 0
        st[1] += 1
        st[2] += r["confidence"]
    if not stats:
        return None
    best = max(stats, key=lambda i: (stats[i][0], stats[i][1], stats[i][2] / stats[i][1], -i))
    n_at, n_raw, tot = stats[best]
    return {"frame_index": best, "raw_keypoints": int(n_raw), "raw_keypoints_at_or_above_threshold": int(n_at), "threshold": threshold,
            "mean_raw_confidence": round(tot / n_raw, 4), "n_frames": n_frames,
            "rule": "most landmarks at/above the threshold, then most raw landmarks, then highest mean raw confidence, then earliest frame; independent-sample frames excluded",
            "caveat": "chosen by model confidence: shows the model at its most confident, not typical or correct behaviour"}  # fmt: skip


def frame_label(session_id: str, frame_index: int, timestamp_s: float, fr_rows: list[dict], threshold: float | None, view_supported: bool) -> str:
    """The caption drawn on an annotated frame. One definition, so a frame redrawn later (history) says exactly what the original said."""
    n_valid = sum(1 for r in fr_rows if r["valid"])
    n_raw = sum(1 for r in fr_rows if r["x_px"] is not None)
    n_hi = sum(1 for r in fr_rows if r["x_px"] is not None and threshold is not None and r["confidence"] >= threshold)
    if view_supported:
        status = fr_rows[0]["status"] if fr_rows and n_valid == 0 else "-"
        return f"{session_id} f={frame_index} t={timestamp_s:.3f}s valid={n_valid}/{len(fr_rows)} {status}"
    # unsupported view: raw points are shown, never as valid, and never described as low confidence
    return f"{session_id} f={frame_index} EXPLORATORY raw={n_raw}/{len(fr_rows)} >=thr={n_hi} (view unsupported, none valid)"


def draw_overlay(img: np.ndarray, frame_rows: list[dict], label: str, threshold: float | None = None, names: bool = False) -> np.ndarray:
    """Raw landmark overlay. Green filled = accepted (valid). Blue filled = raw confidence at/above the threshold but NOT valid (unsupported
    view: exploratory). Hollow red = raw confidence below the threshold (or not accepted when no threshold is given). ``names`` writes landmark
    names. No skeleton lines are drawn: the upstream skeleton is not part of what HamsterSense has verified."""
    out = img.copy()
    k = max(1.0, out.shape[1] / 640.0)  # keep markers and text readable on tall phone videos
    rad, th = max(4, int(round(4 * k))), max(1, int(round(k)))
    for r in frame_rows:
        if r["x_px"] is None:
            continue
        c = (int(round(r["x_px"])), int(round(r["y_px"])))
        hi = threshold is not None and r.get("confidence") is not None and r["confidence"] >= threshold
        if r["valid"]:
            cv2.circle(out, c, rad, (0, 255, 0), -1, cv2.LINE_AA)  # filled green: accepted
        elif hi:
            cv2.circle(out, c, rad, (255, 170, 0), -1, cv2.LINE_AA)  # filled blue: raw at/above threshold, not valid (exploratory)
            cv2.circle(out, c, rad + th, (255, 255, 255), th, cv2.LINE_AA)
        else:
            cv2.circle(out, c, rad, (0, 0, 255), th, cv2.LINE_AA)  # hollow red: raw below threshold
        if names:
            cv2.putText(out, str(r["landmark"]), (c[0] + rad + 2, c[1] - rad), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * k, (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.putText(out, str(r["landmark"]), (c[0] + rad + 2, c[1] - rad), cv2.FONT_HERSHEY_SIMPLEX, 0.38 * k, (255, 255, 255), th, cv2.LINE_AA)
    if label:  # an empty label draws no caption (the consumer preview has no text on the picture)
        cv2.putText(out, label, (6, int(16 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (0, 0, 0), th + 2, cv2.LINE_AA)
        cv2.putText(out, label, (6, int(16 * k)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * k, (255, 255, 255), th, cv2.LINE_AA)
    return out


def write_annotated_outputs(
    video: VideoReader,
    rows: list[dict],
    out_video: Path,
    review_dir: Path,
    review: dict[int, str],
    session_id: str,
    blind_frames: frozenset | set = frozenset(),
    threshold: float | None = None,
    best_frame: int | None = None,
    view_supported: bool = True,
) -> None:
    """Write the annotated video and review PNGs.

    Frames in ``blind_frames`` (independent evaluation sample) are written WITHOUT keypoints so that
    model predictions are not shown for frames that will be annotated as independent reference.
    """
    by_frame: dict[int, list[dict]] = {}
    for r in rows:
        by_frame.setdefault(r["frame_index"], []).append(r)
    fps = video.info.fps_nominal or 30.0
    vw = cv2.VideoWriter(
        str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (video.info.width, video.info.height)
    )
    if not vw.isOpened():
        raise RuntimeError("OpenCV could not open an mp4 writer for the annotated video")
    review_dir.mkdir(parents=True, exist_ok=True)
    try:
        for fr in video.frames():
            if fr.index in blind_frames:
                vw.write(draw_overlay(fr.image, [], f"{session_id} f={fr.index} independent sample frame: predictions hidden"))
                continue
            fr_rows = by_frame.get(fr.index, [])
            label = frame_label(session_id, fr.index, fr.timestamp_s, fr_rows, threshold, view_supported)
            vw.write(draw_overlay(fr.image, fr_rows, label, threshold))
            if fr.index in review:
                cv2.imwrite(str(review_dir / f"frame_{fr.index:06d}_raw.png"), fr.image)
                cv2.imwrite(str(review_dir / f"frame_{fr.index:06d}_overlay.png"), draw_overlay(fr.image, fr_rows, label, threshold))
            if fr.index == best_frame:
                cv2.imwrite(str(out_video.parent / "best_frame_raw.png"), fr.image)
                cv2.imwrite(str(out_video.parent / "best_frame_overlay.png"), draw_overlay(fr.image, fr_rows, label, threshold, names=True))
    finally:
        vw.release()

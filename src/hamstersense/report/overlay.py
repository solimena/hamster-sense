"""Annotated video and manual review frames."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from hamstersense.io.video import VideoReader


def select_review_frames(rows: list[dict], n_frames: int, n: int = 20, exclude: frozenset | set = frozenset()) -> dict[int, str]:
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
        if r["valid"]:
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

    add(sorted(range(n_frames), key=lambda i: (cov[i], i))[:quarter], "difficult_low_valid_coverage")
    add(sorted(disp, key=lambda i: (-disp[i], i))[:quarter], "high_pixel_displacement")
    add(sorted(disp, key=lambda i: (disp[i], i))[:quarter], "low_pixel_displacement_not_proof_of_rest")
    spread = np.linspace(0, n_frames - 1, num=min(n, n_frames), dtype=int).tolist()
    add(spread, "evenly_spaced")
    add([i for i in range(n_frames)], "evenly_spaced_fill")  # only used if exclusions left gaps
    return dict(sorted(chosen.items()))


def draw_overlay(img: np.ndarray, frame_rows: list[dict], label: str) -> np.ndarray:
    out = img.copy()
    for r in frame_rows:
        if r["x_px"] is None:
            continue
        c = (int(round(r["x_px"])), int(round(r["y_px"])))
        if r["valid"]:
            cv2.circle(out, c, 4, (0, 255, 0), -1, cv2.LINE_AA)  # filled green: accepted
        else:
            cv2.circle(out, c, 4, (0, 0, 255), 1, cv2.LINE_AA)  # hollow red: raw but not accepted
    cv2.putText(out, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def write_annotated_outputs(
    video: VideoReader,
    rows: list[dict],
    out_video: Path,
    review_dir: Path,
    review: dict[int, str],
    session_id: str,
    blind_frames: frozenset | set = frozenset(),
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
            n_valid = sum(1 for r in fr_rows if r["valid"])
            status = fr_rows[0]["status"] if fr_rows and n_valid == 0 else "-"
            label = f"{session_id} f={fr.index} t={fr.timestamp_s:.3f}s valid={n_valid}/{len(fr_rows)} {status}"
            vw.write(draw_overlay(fr.image, fr_rows, label))
            if fr.index in review:
                cv2.imwrite(str(review_dir / f"frame_{fr.index:06d}_raw.png"), fr.image)
                cv2.imwrite(str(review_dir / f"frame_{fr.index:06d}_overlay.png"), draw_overlay(fr.image, fr_rows, label))
    finally:
        vw.release()

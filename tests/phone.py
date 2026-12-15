"""Builders for phone-style test videos (stored frame + rotation metadata). Synthetic, generated at runtime."""

import subprocess
from pathlib import Path

import cv2
import numpy as np

from hamstersense.media import find_ffmpeg

STORED_W, STORED_H = 200, 120
BLOB = (40, 25)  # (x, y) of the white blob in the STORED frame
DOT = (150, 90)


def have_ffmpeg() -> bool:
    return find_ffmpeg() is not None


def make_phone_clip(path: Path, rotation_cw: int = 0, w: int = STORED_W, h: int = STORED_H, n: int = 12, suffix: str | None = None) -> Path:
    """Stored frame w x h with a white blob at BLOB; display rotation metadata `rotation_cw` (as written by phones) is attached via ffmpeg."""
    path = Path(path)
    raw = path.with_name(path.stem + "_raw.avi")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 10, (w, h))
    for _ in range(n):
        f = np.zeros((h, w, 3), np.uint8)
        cv2.circle(f, BLOB, 9, (255, 255, 255), -1)
        cv2.circle(f, DOT, 4, (0, 0, 255), -1)
        vw.write(f)
    vw.release()
    ff = find_ffmpeg()
    out = path if suffix is None else path.with_suffix(suffix)
    if out.suffix.lower() in (".avi", ".mkv", ".webm") and rotation_cw == 0:
        cmd = [ff, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out)]
        if out.suffix.lower() == ".webm":
            cmd = [ff, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libvpx-vp9", str(out)]
        subprocess.run(cmd, check=True)
    else:
        tmp = path.with_name(path.stem + "_h264.mp4")
        subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", str(tmp)], check=True)
        # ffmpeg's -display_rotation is counter-clockwise: the clockwise display rotation k is written as (360 - k) % 360
        subprocess.run([ff, "-y", "-loglevel", "error", "-display_rotation:v", str((360 - rotation_cw) % 360), "-i", str(tmp), "-c", "copy", str(out)], check=True)
    return out

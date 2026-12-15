"""Browser-compatible video encoding for playback (H.264 / yuv420p / faststart).

The pipeline writes annotated.mp4 with OpenCV's ``mp4v`` (MPEG-4 part 2), which most browsers cannot play.
This module re-encodes a copy for display; the analysis artifacts are untouched.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


class MediaError(RuntimeError):
    """Encoding unavailable or failed (message is user-actionable)."""


def find_ffmpeg() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # DeepLabCut depends on imageio-ffmpeg, which ships a binary
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def transcode_h264(src: str | Path, dst: str | Path, max_width: int = 960, crf: int = 26) -> Path:
    """Write a browser-playable copy of ``src`` at ``dst`` (no audio, even dimensions, width capped)."""
    ff = find_ffmpeg()
    if ff is None:
        raise MediaError("ffmpeg was not found: browser playback is unavailable (the analysis outputs are unaffected). "
                         "In Colab ffmpeg is preinstalled; locally install ffmpeg.")
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise MediaError(f"video to encode not found: {src.name}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    vf = f"scale='min({int(max_width)},iw)':-2,format=yuv420p"
    cmd = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-an", "-vf", vf,
           "-c:v", "libx264", "-preset", "veryfast", "-crf", str(int(crf)), "-movflags", "+faststart", str(dst)]  # fmt: skip
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not dst.is_file() or dst.stat().st_size == 0:
        dst.unlink(missing_ok=True)
        raise MediaError(f"H.264 encoding failed (ffmpeg without libx264?): {r.stderr.strip()[-300:]}")
    return dst


def probe_video(path: str | Path) -> dict:
    """codec/pix_fmt/size via ffprobe (used by tests and the dashboard); {} if ffprobe is unavailable."""
    probe = shutil.which("ffprobe")
    if probe is None:
        return {}
    r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,pix_fmt,width,height,nb_frames", "-of", "json", str(path)],
                       capture_output=True, text=True)  # fmt: skip
    try:
        return json.loads(r.stdout)["streams"][0]
    except (ValueError, KeyError, IndexError):
        return {}

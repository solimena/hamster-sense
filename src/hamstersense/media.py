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


class InputVideoError(MediaError):
    """The user's video cannot be prepared for analysis (message is shown to the user as written)."""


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


# --------------------------------------------------------------------------------------------------
# Input normalization (phone videos): apply rotation metadata and convert to an analysis copy
# --------------------------------------------------------------------------------------------------
SUPPORTED_INPUT_SUFFIXES = (".mp4", ".mov", ".m4v", ".3gp", ".avi", ".mkv", ".webm", ".mts", ".mpg", ".mpeg")


def probe_stream(path: str | Path) -> dict:
    """Stream facts via ffprobe, incl. the display rotation in degrees *clockwise* (``rotation_cw_deg``; None if unknown)."""
    probe = shutil.which("ffprobe")
    if probe is None:
        return {}
    r = subprocess.run([probe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=codec_name,pix_fmt,width,height,nb_frames,avg_frame_rate,r_frame_rate:stream_tags=rotate:stream_side_data=rotation",
                        "-show_entries", "format=duration,format_name", "-of", "json", str(path)], capture_output=True, text=True)  # fmt: skip
    try:
        d = json.loads(r.stdout)
        s = d["streams"][0]
    except (ValueError, KeyError, IndexError):
        return {}
    rot_ccw = None
    for sd in s.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot_ccw = float(sd["rotation"])  # ffprobe: degrees counter-clockwise to apply for display
    if rot_ccw is None and "rotate" in (s.get("tags") or {}):
        rot_ccw = -float(s["tags"]["rotate"])  # legacy tag: clockwise degrees
    s["rotation_cw_deg"] = 0 if rot_ccw is None else int(round(-rot_ccw)) % 360
    s["format"] = d.get("format", {})
    return s


def analysis_to_stored_matrix(rotation_cw_deg: int, analysis_w: int, analysis_h: int) -> list[list[float]]:
    """2x3 affine mapping a point (x, y) in the upright analysis frame to the *stored* (unrotated) frame of the original file.

    Convention: pixel-index coordinates (pixel centres at integers), origin top-left, y down. ``rotation_cw_deg`` is the clockwise
    rotation the player applies for display (what ffmpeg's autorotate applied to make the analysis frame).
    """
    k = rotation_cw_deg % 360
    if k == 0:
        return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    if k == 90:  # x0 = y1, y0 = (W1-1) - x1
        return [[0.0, 1.0, 0.0], [-1.0, 0.0, float(analysis_w - 1)]]
    if k == 180:
        return [[-1.0, 0.0, float(analysis_w - 1)], [0.0, -1.0, float(analysis_h - 1)]]
    if k == 270:  # x0 = (H1-1) - y1, y0 = x1
        return [[0.0, -1.0, float(analysis_h - 1)], [1.0, 0.0, 0.0]]
    raise ValueError(f"unsupported rotation {rotation_cw_deg}")


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _needs_conversion(src: Path, info: dict) -> tuple[bool, list[str]]:
    reasons = []
    if (info.get("rotation_cw_deg") or 0) != 0:
        reasons.append(f"rotation metadata ({info['rotation_cw_deg']} deg clockwise) applied to the pixels")
    if src.suffix.lower() not in (".mp4", ".mov"):
        reasons.append(f"container {src.suffix.lower()} converted to mp4")
    try:
        from hamstersense.io.video import VideoError, VideoReader

        VideoReader(src)
    except VideoError as e:
        reasons.append(f"not readable as-is by the analysis decoder ({str(e)[:80]})")
    return bool(reasons), reasons


def normalize_video(src: str | Path, dst_dir: str | Path) -> dict:
    """Make an upright, analysis-ready copy of an uploaded video and record full coordinate provenance.

    * Already upright .mp4/.mov that the decoder reads: used **as is** (no re-encoding, ``converted=False``).
    * Otherwise ffmpeg applies the rotation metadata, converts to H.264/yuv420p mp4 at the **original resolution** (no scaling, no cropping
      except at most one pixel row/column to make the dimensions even), keeps every frame (no frame-rate conversion) and drops audio.
    The returned dict (``analysis_video`` path + provenance) is what the report and exports cite; analysis coordinates live in the analysis frame
    and ``analysis_to_stored_matrix`` maps them back to the stored frame of the original file.
    """
    src, dst_dir = Path(src), Path(dst_dir)
    if not src.is_file():
        raise InputVideoError(f"video not found: {src.name}")
    if src.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
        raise InputVideoError(f"unsupported video type {src.suffix or '(no extension)'}; use one of: {', '.join(SUPPORTED_INPUT_SUFFIXES)}")
    info = probe_stream(src)
    convert, reasons = _needs_conversion(src, info)
    rot = info.get("rotation_cw_deg")
    prov: dict = {
        "schema": "hamstersense.input_conversion/1", "original_file_name": src.name, "original_sha256": _sha256(src),
        "original_bytes": src.stat().st_size, "original_codec": info.get("codec_name"),
        "original_stored_size_px": [info.get("width"), info.get("height")], "original_rotation_cw_deg": rot, "converted": convert,
        "reasons": reasons,
    }  # fmt: skip
    if not convert:
        prov.update(analysis_video=src, analysis_sha256=prov["original_sha256"], analysis_size_px=[info.get("width"), info.get("height")],
                    transform="none: the original file is analysed as-is", analysis_to_stored_matrix=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                    coordinate_convention="pixel-index coordinates, origin top-left, y down; analysis frame == stored frame")  # fmt: skip
        return prov
    ff = find_ffmpeg()
    if ff is None:
        raise InputVideoError("This video needs conversion but ffmpeg is not available in this runtime.")
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{src.stem}_analysis.mp4"
    vf = "scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p"  # autorotate happens before the filter graph
    base = [ff, "-y", "-hide_banner", "-loglevel", "error", "-i", str(src), "-map", "0:v:0", "-an", "-vf", vf, "-c:v", "libx264",
            "-preset", "veryfast", "-crf", "16", "-movflags", "+faststart"]  # fmt: skip
    for sync in (["-fps_mode", "passthrough"], ["-vsync", "passthrough"]):  # option name differs between ffmpeg versions
        r = subprocess.run(base + sync + [str(dst)], capture_output=True, text=True)
        if r.returncode == 0 and dst.is_file() and dst.stat().st_size > 0:
            break
        dst.unlink(missing_ok=True)
    else:
        raise InputVideoError("This video could not be converted. Try exporting it as a standard MP4 (H.264) from your phone or editor. "
                         f"(ffmpeg: {r.stderr.strip()[-200:]})")
    from hamstersense.io.video import VideoError, VideoReader

    try:
        out = VideoReader(dst)
    except VideoError as e:
        raise InputVideoError(f"The converted video could not be read back: {e}") from e
    if out.info.orientation_meta_deg not in (None, 0):
        raise InputVideoError("The converted video still carries rotation metadata; it cannot be analysed safely.")
    w1, h1 = out.info.width, out.info.height
    sw, sh = (info.get("width"), info.get("height"))
    if sw and sh:
        ew, eh = (sh, sw) if (rot or 0) in (90, 270) else (sw, sh)
        ew, eh = ew - ew % 2, eh - eh % 2
        if (w1, h1) != (ew, eh):
            raise InputVideoError(f"Unexpected size after conversion ({w1}x{h1}, expected {ew}x{eh}); refusing to analyse.")
    prov.update(analysis_video=dst, analysis_sha256=out.sha256, analysis_size_px=[w1, h1], analysis_frames=out.info.frame_count_decoded,
                transform=(f"ffmpeg autorotate applied {rot or 0} deg clockwise; H.264 yuv420p crf16, no scaling, no cropping beyond making sizes even "
                           "(at most 1 px), all frames kept, audio dropped"),
                analysis_to_stored_matrix=analysis_to_stored_matrix(rot or 0, w1, h1) if rot is not None else None,
                coordinate_convention="pixel-index coordinates (centres at integers), origin top-left, y down; matrix is 2x3 [x0,y0]=M*[x1,y1,1] "
                                      "from the analysis frame to the stored frame of the original file (null if the rotation could not be read)")  # fmt: skip
    return prov

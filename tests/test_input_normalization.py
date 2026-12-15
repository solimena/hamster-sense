"""Phone-video normalization: rotation applied, supported conversion, and coordinate provenance (needs ffmpeg; skipped otherwise)."""

import json

import cv2
import numpy as np
import pytest
from phone import BLOB, STORED_H, STORED_W, have_ffmpeg, make_phone_clip

from hamstersense.io.video import VideoReader
from hamstersense.media import InputVideoError, MediaError, analysis_to_stored_matrix, normalize_video, probe_stream

pytestmark = pytest.mark.skipif(not have_ffmpeg() or not __import__("shutil").which("ffprobe"), reason="ffmpeg/ffprobe missing: input normalization NOT TESTED")


def _blob_centroid(video_path, frame=0):
    cap = cv2.VideoCapture(str(video_path))
    for _ in range(frame + 1):
        ok, img = cap.read()
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ys, xs = np.nonzero(g > 200)
    return xs.mean(), ys.mean()


def test_upright_mp4_is_used_as_is_without_reencoding(tmp_path):
    p = make_phone_clip(tmp_path / "up.mp4", 0)
    r = normalize_video(p, tmp_path / "n")
    assert r["converted"] is False and r["analysis_video"] == p and r["analysis_sha256"] == r["original_sha256"]
    assert r["analysis_to_stored_matrix"] == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]] and not (tmp_path / "n").exists()


@pytest.mark.parametrize("rot", [90, 180, 270])
def test_rotation_is_applied_and_coordinates_map_back_to_the_stored_frame(tmp_path, rot):
    p = make_phone_clip(tmp_path / f"r{rot}.mp4", rot)
    assert probe_stream(p)["rotation_cw_deg"] == rot
    r = normalize_video(p, tmp_path / "n")
    assert r["converted"] is True and r["original_rotation_cw_deg"] == rot and r["original_stored_size_px"] == [STORED_W, STORED_H]
    w, h = r["analysis_size_px"]
    assert (w, h) == ((STORED_H, STORED_W) if rot in (90, 270) else (STORED_W, STORED_H))
    v = VideoReader(r["analysis_video"])
    assert v.info.orientation_meta_deg in (None, 0) and v.sha256 == r["analysis_sha256"]  # no rotation metadata left: no ambiguity
    cx, cy = _blob_centroid(r["analysis_video"])
    x0, y0 = np.array(r["analysis_to_stored_matrix"]) @ np.array([cx, cy, 1.0])
    assert abs(x0 - BLOB[0]) < 1.0 and abs(y0 - BLOB[1]) < 1.0  # analysis-frame pixel -> original stored-frame pixel
    assert "autorotate applied" in r["transform"] and "no scaling" in r["transform"]
    assert r["original_sha256"] != r["analysis_sha256"] and r["original_file_name"] == p.name
    assert v.info.frame_count_decoded == 12  # every frame kept


def test_matrix_helper_rejects_odd_angles_and_is_consistent():
    with pytest.raises(ValueError):
        analysis_to_stored_matrix(45, 10, 10)
    for k in (0, 90, 180, 270):  # mapping the four analysis corners stays inside the stored frame
        w1, h1 = (120, 200) if k in (90, 270) else (200, 120)
        m = np.array(analysis_to_stored_matrix(k, w1, h1))
        for x, y in ((0, 0), (w1 - 1, 0), (0, h1 - 1), (w1 - 1, h1 - 1)):
            x0, y0 = m @ np.array([x, y, 1.0])
            assert 0 <= x0 <= STORED_W - 1 and 0 <= y0 <= STORED_H - 1


@pytest.mark.parametrize("suffix", [".avi", ".mkv", ".webm"])
def test_other_containers_are_converted_with_frames_and_size_kept(tmp_path, suffix):
    p = make_phone_clip(tmp_path / "x.mp4", 0, suffix=suffix)
    r = normalize_video(p, tmp_path / "n")
    assert r["converted"] is True and r["analysis_video"].suffix == ".mp4" and r["analysis_size_px"] == [STORED_W, STORED_H]
    assert any("converted to mp4" in x for x in r["reasons"]) and VideoReader(r["analysis_video"]).info.frame_count_decoded == 12


def test_unsupported_and_unreadable_inputs_give_human_messages(tmp_path):
    (tmp_path / "doc.pdf").write_bytes(b"x")
    with pytest.raises(InputVideoError, match="unsupported video type .pdf"):
        normalize_video(tmp_path / "doc.pdf", tmp_path / "n")
    (tmp_path / "junk.mp4").write_bytes(b"not a video" * 50)
    with pytest.raises(MediaError) as e:
        normalize_video(tmp_path / "junk.mp4", tmp_path / "n")
    assert "converted" in str(e.value).lower() or "standard MP4" in str(e.value)
    with pytest.raises(InputVideoError, match="not found"):
        normalize_video(tmp_path / "missing.mp4", tmp_path / "n")


def test_provenance_is_json_serializable_after_path_conversion(tmp_path):
    r = normalize_video(make_phone_clip(tmp_path / "p.mp4", 90), tmp_path / "n")
    json.dumps({k: (str(v) if k == "analysis_video" else v) for k, v in r.items()})

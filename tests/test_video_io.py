import shutil

import cv2
import numpy as np
import pytest

from hamstersense.io.video import (
    TIMING_DECODER_PTS,
    TIMING_FALLBACK,
    VideoError,
    VideoReader,
    _timestamps_or_fallback,
)


def test_reads_synthetic_metadata(synth_clip):
    v = VideoReader(synth_clip)
    i = v.info
    assert (i.width, i.height) == (320, 240)
    assert i.frame_count_decoded == 90
    assert i.fps_nominal == pytest.approx(30.0)
    assert i.timing_source == TIMING_DECODER_PTS
    assert i.timestamps_s[0] == 0.0
    assert np.allclose(np.diff(i.timestamps_s), 1 / 30, atol=1e-3)
    assert i.duration_s == pytest.approx(3.0, abs=0.01)
    assert len(v.sha256) == 64
    assert sum(1 for _ in v.frames()) == 90


def test_missing_file(tmp_path):
    with pytest.raises(VideoError, match="not found"):
        VideoReader(tmp_path / "nope.mp4")


def test_unsupported_extension(tmp_path):
    p = tmp_path / "a.avi"
    p.write_bytes(b"x")
    with pytest.raises(VideoError, match="unsupported container"):
        VideoReader(p)


def test_empty_file(tmp_path):
    p = tmp_path / "a.mp4"
    p.write_bytes(b"")
    with pytest.raises(VideoError, match="empty"):
        VideoReader(p)


def test_corrupt_file(tmp_path):
    p = tmp_path / "a.mp4"
    p.write_bytes(b"this is not a video" * 100)
    with pytest.raises(VideoError):
        VideoReader(p)


def test_truncated_file_does_not_crash(synth_clip, tmp_path):
    p = tmp_path / "t.mp4"
    data = synth_clip.read_bytes()
    p.write_bytes(data[: len(data) // 3])
    try:
        v = VideoReader(p)
    except VideoError:
        return  # clear rejection is acceptable
    assert v.info.frame_count_decoded < 90  # or decoded fewer frames, never fabricated ones


def test_timestamp_fallback_is_flagged():
    ts, src, warns = _timestamps_or_fallback([0.0, 0.0, 0.0, 0.0], 25.0)
    assert src == TIMING_FALLBACK and warns
    assert ts == pytest.approx([0, 0.04, 0.08, 0.12])
    ts, src, warns = _timestamps_or_fallback([0.0, 40.0, 80.0], 25.0)
    assert src == TIMING_DECODER_PTS and not warns


def test_no_fps_and_no_timestamps_rejected():
    with pytest.raises(VideoError):
        _timestamps_or_fallback([0.0, 0.0], None)

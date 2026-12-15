import numpy as np

from hamstersense.quality.checks import QualityConfig, assess_frame


def test_dark_and_flat_frame_flagged():
    img = np.zeros((50, 50, 3), np.uint8)
    q = assess_frame(img, "top_down_fixed", QualityConfig())
    assert q["light"] == "flagged" and q["blur"] == "flagged"


def test_unimplemented_checks_are_unknown_never_pass():
    img = np.random.default_rng(0).integers(80, 160, (50, 50, 3), dtype=np.uint8)
    q = assess_frame(img, "top_down_fixed", QualityConfig())
    for k in ("camera_movement", "occlusion", "out_of_frame"):
        assert q[k] == "unknown"
    assert q["light"] == "ok" and q["blur"] == "ok"


def test_view_is_declared_not_inferred():
    img = np.zeros((10, 10, 3), np.uint8)
    cfg = QualityConfig()
    assert assess_frame(img, "handheld", cfg)["view"] == "unsupported"
    assert assess_frame(img, "unknown", cfg)["view"] == "unknown"
    assert assess_frame(img, "top_down_fixed", cfg)["view"] == "declared_supported"

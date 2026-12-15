"""Real-model smoke test: NEVER part of CI. Skipped unless a user-provided clip is supplied.

    HAMSTERSENSE_SMOKE_VIDEO=/path/to/private_clip.mp4 \\
    HAMSTERSENSE_SMOKE_CAMERA_VIEW=top_down_fixed \\
    HAMSTERSENSE_WEIGHTS_AUTHORIZATION=academic-noncommercial pytest -m real_inference -rs -s

Requires `pip install -e .[dlc]` and network access to download weights (academic, non-commercial license, see
docs/DEPENDENCIES.md). The camera view must be declared by you (default: unknown, which is flagged, not assumed).
The test only checks that inference RUNS and that detections are COUNTED; a non-empty CSV is not a detection and
zero detections is a valid outcome. It makes no accuracy claim. Record the printed outcome by hand.
"""

import json
import os

import pytest

pytestmark = pytest.mark.real_inference

VIDEO = os.environ.get("HAMSTERSENSE_SMOKE_VIDEO")
VIEW = os.environ.get("HAMSTERSENSE_SMOKE_CAMERA_VIEW", "unknown")
AUTH = os.environ.get("HAMSTERSENSE_WEIGHTS_AUTHORIZATION")  # your attestation; no default on purpose


@pytest.mark.skipif(not VIDEO, reason="NOT RUN: no user-provided clip (set HAMSTERSENSE_SMOKE_VIDEO)")
@pytest.mark.skipif(not AUTH, reason="NOT RUN: set HAMSTERSENSE_WEIGHTS_AUTHORIZATION (see docs/DEPENDENCIES.md)")
def test_dlc_runs_on_user_clip_and_counts_detections(tmp_path):
    from hamstersense.pipeline import run_pipeline
    from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse

    meta = run_pipeline(VIDEO, tmp_path, DLCSuperAnimalTopViewMouse(weights_authorization=AUTH), camera_view=VIEW)
    ds = json.loads((tmp_path / "quality_summary.json").read_text())["detection_summary"]
    print("SMOKE OUTCOME:", json.dumps({"camera_view": VIEW, **ds}))
    assert meta["model"]["is_scientific_inference"]
    assert ds["outcome"] in ("zero_detections", "detections_present_none_accepted", "accepted_keypoints_present")
    assert ds["frames_total"] == meta["video"]["frame_count_decoded"]
    assert ds["accepted_keypoints_total"] >= 0

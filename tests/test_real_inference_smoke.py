"""Real-model smoke test: NEVER part of CI. Skipped unless a user-provided clip is supplied.

    HAMSTERSENSE_SMOKE_VIDEO=/path/to/private_clip.mp4 pytest -m real_inference -rs

Requires `pip install -e .[dlc]` and network access to download weights (academic, non-commercial license).
It only checks that inference runs and exports parse; it makes NO accuracy claim. Record the outcome by hand.
"""

import os

import pytest

pytestmark = pytest.mark.real_inference

VIDEO = os.environ.get("HAMSTERSENSE_SMOKE_VIDEO")


@pytest.mark.skipif(not VIDEO, reason="NOT RUN: no user-provided clip (set HAMSTERSENSE_SMOKE_VIDEO)")
def test_dlc_runs_on_user_clip(tmp_path):
    from hamstersense.pipeline import run_pipeline
    from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse
    from hamstersense.report.exports import read_pose_csv

    meta = run_pipeline(VIDEO, tmp_path, DLCSuperAnimalTopViewMouse(), camera_view="top_down_fixed")
    rows = read_pose_csv(tmp_path / "pose.csv")
    assert meta["model"]["is_scientific_inference"] and rows

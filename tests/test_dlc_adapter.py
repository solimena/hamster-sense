"""Contract tests for the DeepLabCut adapter WITHOUT deeplabcut installed.

Stubs below mirror the verified deeplabcut==3.0.3 signature/result layout. They test adapter
plumbing only; they are not model outputs and must never be reported as such.
"""

import sys
import types

import numpy as np
import pandas as pd
import pytest

from hamstersense.pipeline import run_pipeline
from hamstersense.pose import dlc
from hamstersense.pose.protocol import AdapterUnavailable, PoseEstimator
from hamstersense.report.exports import read_pose_csv


AUTH = "academic-noncommercial"  # test attestation only


def _stub_fn(videos, superanimal_name, model_name, detector_name=None, scale_list=None, video_extensions=None,
             dest_folder=None, cropping=None, video_adapt=False, plot_trajectories=False, batch_size=1,
             detector_batch_size=1, pcutoff=0.1, max_individuals=10, device="auto", create_labeled_video=True):
    raise NotImplementedError


def _fake_module(version="3.0.3", fn=_stub_fn):
    return types.SimpleNamespace(__version__=version, video_inference_superanimal=fn)


def _structure_df(n_frames=4, bodyparts=("nose", "left_ear", "right_ear"), ind="animal0"):
    """Structure fixture with the verified column layout. Values are arbitrary placeholders."""
    cols = pd.MultiIndex.from_product([["DLC_scorer"], [ind], list(bodyparts), ["x", "y", "likelihood"]],
                                      names=["scorer", "individuals", "bodyparts", "coords"])  # fmt: skip
    data = np.tile([10.0, 20.0, 0.8], (n_frames, len(bodyparts)))
    df = pd.DataFrame(data, columns=cols, index=range(n_frames))
    df.loc[1, ("DLC_scorer", ind, "nose", "x")] = np.nan  # NaN -> missing
    df.loc[1, ("DLC_scorer", ind, "nose", "y")] = np.nan
    df.loc[1, ("DLC_scorer", ind, "nose", "likelihood")] = np.nan
    for b in bodyparts:  # whole frame empty -> not detected
        for k in ("x", "y", "likelihood"):
            df.loc[2, ("DLC_scorer", ind, b, k)] = np.nan
    return df


def test_adapter_is_a_pose_estimator():
    assert isinstance(dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH), PoseEstimator)


def test_native_landmarks_match_verified_list():
    assert len(dlc.NATIVE_LANDMARKS) == 27 and dlc.NATIVE_LANDMARKS[0] == "nose"
    assert "mouse_center" in dlc.NATIVE_LANDMARKS


def test_parse_preserves_native_values_and_missing():
    preds = dlc.parse_superanimal_dataframe(_structure_df(), 4)
    assert [p.detected for p in preds] == [True, True, False, True]
    assert preds[0].keypoints["nose"].confidence == 0.8 and preds[0].keypoints["nose"].x == 10.0
    assert preds[1].keypoints["nose"].x is None and preds[1].keypoints["left_ear"].x == 10.0
    assert all(k.x is None for k in preds[2].keypoints.values())


def test_parse_negative_likelihood_sentinel_is_missing():
    df = _structure_df()
    df.loc[0, ("DLC_scorer", "animal0", "nose", "likelihood")] = -1.0
    assert dlc.parse_superanimal_dataframe(df, 4)[0].keypoints["nose"].x is None


def test_parse_rejects_changed_layout_and_multiple_individuals():
    df = _structure_df()
    with pytest.raises(AdapterUnavailable, match="column levels"):
        dlc.parse_superanimal_dataframe(df.droplevel("scorer", axis=1), 4)
    both = pd.concat([_structure_df(), _structure_df(ind="animal1")], axis=1)
    with pytest.raises(AdapterUnavailable, match="exactly one individual"):
        dlc.parse_superanimal_dataframe(both, 4)


def test_check_upstream_ok_and_failures(monkeypatch):
    assert dlc.check_upstream_api(_fake_module())["matches_tested"] is True
    with pytest.raises(AdapterUnavailable, match="differs from the tested"):
        dlc.check_upstream_api(_fake_module("3.1.0"))
    assert dlc.check_upstream_api(_fake_module("3.1.0"), allow_untested_version=True)["matches_tested"] is False
    with pytest.raises(AdapterUnavailable, match="lacks required parameters"):
        dlc.check_upstream_api(_fake_module(fn=lambda videos, superanimal_name: None))
    with pytest.raises(AdapterUnavailable, match="not found"):
        dlc.check_upstream_api(types.SimpleNamespace(__version__="3.0.3"))

    def boom(name):
        raise ImportError("no module")

    monkeypatch.setattr(dlc.importlib, "import_module", boom)
    with pytest.raises(AdapterUnavailable, match="hamstersense\\[dlc\\]"):
        dlc.check_upstream_api()


def test_predict_calls_verified_api_and_parses(synth_clip, tmp_path, monkeypatch):
    calls = {}
    from hamstersense.io.video import VideoReader

    v = VideoReader(synth_clip)

    def fn(videos, superanimal_name, model_name, detector_name=None, scale_list=None, video_extensions=None,
           dest_folder=None, cropping=None, video_adapt=False, plot_trajectories=False, batch_size=1,
           detector_batch_size=1, pcutoff=0.1, max_individuals=10, device="auto", create_labeled_video=True):
        calls.update(dict(videos=videos, sa=superanimal_name, model=model_name, det=detector_name,
                          maxind=max_individuals, adapt=video_adapt, lv=create_labeled_video))  # fmt: skip
        return {videos[0]: _structure_df(n_frames=v.info.frame_count_decoded, bodyparts=dlc.NATIVE_LANDMARKS)}

    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module(fn=fn))
    ad = dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH)
    preds = ad.predict(v)
    assert calls == dict(videos=[str(synth_clip)], sa="superanimal_topviewmouse", model="hrnet_w32",
                         det="fasterrcnn_resnet50_fpn_v2", maxind=1, adapt=False, lv=False)  # fmt: skip
    assert len(preds) == 90
    info = ad.info()
    assert info.is_scientific_inference and info.details["upstream_api"]["matches_tested"]
    assert info.revision is None and "non-commercial" in info.license_note


def test_predict_no_detections_runtimeerror_becomes_no_detection(synth_clip, tmp_path, monkeypatch):
    def fn(*a, **k):
        raise RuntimeError("No pose predictions were made for video x. Were no individuals detected?")

    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module(fn=fn))
    monkeypatch.setattr(dlc, "REQUIRED_PARAMS", ())
    run_pipeline(synth_clip, tmp_path, dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH), camera_view="top_down_fixed", session_id="d")
    rows = read_pose_csv(tmp_path / "pose.csv")
    assert {r["status"] for r in rows} == {"no_detection"} and not any(r["valid"] for r in rows)
    assert len(rows) == 90 * 27


def test_other_runtime_errors_propagate(synth_clip, monkeypatch):
    from hamstersense.io.video import VideoReader

    def fn(*a, **k):
        raise RuntimeError("CUDA out of memory")

    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module(fn=fn))
    monkeypatch.setattr(dlc, "REQUIRED_PARAMS", ())
    with pytest.raises(RuntimeError, match="CUDA"):
        dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH).predict(VideoReader(synth_clip))


def test_rotated_video_is_refused(synth_clip, monkeypatch):
    from hamstersense.io.video import VideoReader

    v = VideoReader(synth_clip)
    v.info.orientation_meta_deg = 90
    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module())
    with pytest.raises(AdapterUnavailable, match="rotation metadata"):
        dlc.DLCSuperAnimalTopViewMouse(weights_authorization=AUTH).predict(v)


def test_real_inference_refused_without_weights_authorization(synth_clip, monkeypatch):
    from hamstersense.io.video import VideoReader

    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module())
    for bad in (None, "", "hobby", "yes"):
        with pytest.raises(AdapterUnavailable, match="weights-license authorization") as e:
            dlc.DLCSuperAnimalTopViewMouse(weights_authorization=bad).predict(VideoReader(synth_clip))
        assert "private/hobby use is not assumed" in str(e.value) or "private or hobby" in str(e.value).lower() or "hobby" in str(e.value)
    assert set(dlc.AUTHORIZATION_BASES) == {"academic-noncommercial", "licensor-written-permission"}


def test_authorization_is_recorded_as_unverified_user_attestation(synth_clip, monkeypatch):
    from hamstersense.io.video import VideoReader

    v = VideoReader(synth_clip)
    monkeypatch.setitem(sys.modules, "deeplabcut", _fake_module(
        fn=lambda *a, **k: {str(synth_clip): _structure_df(n_frames=v.info.frame_count_decoded)}))
    monkeypatch.setattr(dlc, "REQUIRED_PARAMS", ())
    ad = dlc.DLCSuperAnimalTopViewMouse(weights_authorization="licensor-written-permission")
    ad.predict(v)
    wa = ad.info().details["weights_authorization"]
    assert wa["declared_by_user"] == "licensor-written-permission" and wa["verified"] is False

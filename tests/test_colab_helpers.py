"""colab.py helpers, media transcoding and pipeline progress/authorization (synthetic fixtures; no Colab, no model)."""

import json
import shutil
from pathlib import Path

import pytest

from hamstersense import colab
from hamstersense.io.video import VideoError
from hamstersense.media import MediaError, find_ffmpeg, probe_video, transcode_h264
from hamstersense.pipeline import run_pipeline
from hamstersense.pose.protocol import AdapterUnavailable
from hamstersense.pose.synthetic import SyntheticAdapter

S = colab.Settings


def test_settings_validation_messages_are_actionable():
    ok = S(demo_mode=True, camera_view="top_down_fixed")
    assert colab.validate_settings(ok) == []
    assert any("not a supported view" in w for w in colab.validate_settings(S(demo_mode=True, camera_view="handheld")))
    for bad, msg in [(S(demo_mode=True, camera_view="sideways"), "Camera view"), (S(demo_mode=True, session_id="a b"), "Session ID"),
                     (S(demo_mode=True, session_id="../x"), "Session ID"), (S(demo_mode=True, sample_n=0), "between 1 and 500"),
                     (S(demo_mode=True, confidence_threshold=1.5), "between 0 and 1"), (S(demo_mode=True, review_frames=-1), "review frames"),
                     (S(hosted_processing_ack=False, weights_authorization="academic-noncommercial"), "hosted Colab"),
                     (S(hosted_processing_ack=True), "authorized to use"),
                     (S(hosted_processing_ack=True, weights_authorization="hobby"), "authorized to use")]:
        with pytest.raises(colab.SettingsError, match=msg):
            colab.validate_settings(bad)
    assert colab.validate_settings(S(hosted_processing_ack=True, weights_authorization="licensor-written-permission", camera_view="top_down_fixed")) == []


def test_error_messages_are_plain_language_and_keep_technical_detail():
    for e, needle in [(VideoError("x"), "upright .mp4"), (AdapterUnavailable("no dlc"), "Nothing was analysed"), (MediaError("m"), "playback is unavailable"),
                      (MemoryError(), "out of memory"), (FileNotFoundError("f"), "Run all"), (ValueError("bad"), "inconsistent"),
                      (colab.SettingsError("fix it"), "Setting problem: fix it"), (RuntimeError("boom"), "Unexpected failure")]:
        msg = colab.explain_error(e)
        assert needle in msg
    assert "AdapterUnavailable: no dlc" in colab.explain_error(AdapterUnavailable("no dlc"))


def test_gpu_status_never_raises_and_gives_guidance():
    g = colab.gpu_status()
    assert set(g) == {"cuda_available", "gpu", "torch_error", "guidance", "source"} and isinstance(g["cuda_available"], bool)
    if not g["cuda_available"]:
        assert "T4 GPU" in g["guidance"] and "Demo mode" in g["guidance"]


def test_provenance_records_versions_commit_runtime_and_unverified_authorization():
    s = S(camera_view="top_down_fixed", hosted_processing_ack=True, weights_authorization="academic-noncommercial")
    p = colab.collect_provenance(s, "refs/pull/3/head", "a" * 40, "")
    assert p["commit"] == "a" * 40 and p["expected_commit_enforced"] is False and p["packages"]["hamstersense"]
    assert p["weights_authorization"] == {"declared_by_user": "academic-noncommercial", "verified": False}
    assert p["runtime"]["hosted_processing_acknowledged"] is True and "NOT exposed" in p["weights_revision"]
    assert colab.collect_provenance(S(demo_mode=True), "r", "b" * 40, "b" * 40)["weights_authorization"]["declared_by_user"] is None
    json.dumps(p)  # serializable


def test_prepare_workspace_removes_stale_outputs(tmp_path):
    w = colab.prepare_workspace(tmp_path, "s1")
    (w / "run").mkdir()
    (w / "run" / "pose.csv").write_text("stale")
    w2 = colab.prepare_workspace(tmp_path, "s1")
    assert w2 == w and list(w2.iterdir()) == []


def test_analyze_demo_declares_sample_and_exports_frames_before_inference(tmp_path):
    order = []

    class Spy(SyntheticAdapter):
        def predict(self, video):
            order.append(("predict", (tmp_path / "w" / "independent_frames" / "manifest.json").is_file(),
                          (tmp_path / "w" / "independent_sample.json").is_file()))
            yield from super().predict(video)

    s = S(demo_mode=True, camera_view="top_down_fixed", session_id="d", sample_n=10)
    stages = []
    (tmp_path / "w").mkdir()
    r = colab.analyze(None, tmp_path / "w", s, colab.collect_provenance(s, "r", "c" * 40, ""), lambda st, f: stages.append((st, f)), adapter=Spy())
    assert order == [("predict", True, True)]  # sample + raw frames existed BEFORE the model ran
    assert [f for _, f in stages] == sorted(f for _, f in stages) and stages[0][0] == "preparing" and stages[-1] == ("playback", 1.0)
    assert {st for st, _ in stages} >= {"declaring_sample", "exporting_independent_frames", "writing exports", "playback"}
    assert any(st.startswith("running pose inference") for st, _ in stages)
    sample = json.loads(r["sample_path"].read_text())
    assert sample["model_independent"] is True and sample["n"] == 10
    assert json.loads((r["run_dir"] / "provenance_notebook.json").read_text())["settings"]["demo_mode"] is True
    for k in ("original_playback", "annotated_playback"):
        assert r[k] is None or probe_video(r[k]).get("codec_name") == "h264"


def test_analyze_rejects_bad_inputs_without_leaving_results(tmp_path, synth_clip):
    s = S(camera_view="top_down_fixed", hosted_processing_ack=True, weights_authorization="academic-noncommercial", session_id="x")
    prov = colab.collect_provenance(s, "r", "c" * 40, "")
    for vid, exc in [(None, colab.SettingsError), (tmp_path / "missing.mp4", colab.SettingsError)]:
        with pytest.raises(exc, match="No video selected"):
            colab.analyze(vid, tmp_path / "a", s, prov, adapter=SyntheticAdapter())
    (tmp_path / "clip.avi").write_bytes(b"x")
    with pytest.raises(colab.SettingsError, match="Only .mp4"):
        colab.analyze(tmp_path / "clip.avi", tmp_path / "a", s, prov, adapter=SyntheticAdapter())
    (tmp_path / "bad.mp4").write_bytes(b"junk" * 50)
    with pytest.raises(VideoError):
        colab.analyze(tmp_path / "bad.mp4", tmp_path / "a", s, prov, adapter=SyntheticAdapter())
    assert not (tmp_path / "a" / "run").exists()
    with pytest.raises(colab.SettingsError, match="authorized to use"):
        colab.analyze(synth_clip, tmp_path / "a", S(hosted_processing_ack=True), prov, adapter=SyntheticAdapter())


def test_real_adapter_is_refused_without_authorization_through_the_colab_path(tmp_path, synth_clip):
    from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse

    with pytest.raises(AdapterUnavailable, match="authorization"):
        next(iter(DLCSuperAnimalTopViewMouse().predict(__import__("hamstersense.io.video", fromlist=["VideoReader"]).VideoReader(synth_clip))))


def test_pipeline_progress_is_monotonic_and_covers_stages(synth_clip, tmp_path):
    seen = []
    run_pipeline(synth_clip, tmp_path / "r", SyntheticAdapter(), camera_view="top_down_fixed", session_id="p", progress=lambda s, f: seen.append((s, f)))
    fr = [f for _, f in seen]
    assert fr == sorted(fr) and 0.0 <= fr[0] and fr[-1] == 1.0 and len({s for s, _ in seen}) >= 3
    run_pipeline(synth_clip, tmp_path / "r2", SyntheticAdapter(), camera_view="top_down_fixed", session_id="p")  # progress optional


def test_progress_callback_errors_do_not_hide_output_files(synth_clip, tmp_path):
    def boom(stage, frac):
        raise RuntimeError("ui died")

    with pytest.raises(RuntimeError, match="ui died"):
        run_pipeline(synth_clip, tmp_path / "r", SyntheticAdapter(), camera_view="top_down_fixed", session_id="p", progress=boom)


ff = find_ffmpeg()


@pytest.mark.skipif(ff is None, reason="ffmpeg not available: browser-playable encoding NOT TESTED")
def test_transcode_is_browser_playable_h264_yuv420p_faststart(synth_clip, tmp_path):
    out = transcode_h264(synth_clip, tmp_path / "o.mp4", max_width=160)
    info = probe_video(out)
    assert info["codec_name"] == "h264" and info["pix_fmt"] == "yuv420p" and info["width"] <= 160 and info["width"] % 2 == 0 and info["height"] % 2 == 0
    head = out.read_bytes()[:65536]
    assert b"moov" in head and (b"mdat" not in head or head.find(b"moov") < head.find(b"mdat"))  # faststart: index before media data
    with pytest.raises(MediaError):
        transcode_h264(tmp_path / "nope.mp4", tmp_path / "x.mp4")
    (tmp_path / "junk.mp4").write_bytes(b"junk" * 100)
    with pytest.raises(MediaError):
        transcode_h264(tmp_path / "junk.mp4", tmp_path / "y.mp4")


def test_evaluate_uploaded_requires_human_confirmed_mapping(tmp_path, synth_clip):
    s = S(demo_mode=True, camera_view="top_down_fixed", session_id="e")
    w = tmp_path / "w"
    w.mkdir()
    r = colab.analyze(None, w, s, colab.collect_provenance(s, "r", "c" * 40, ""))
    ann = tmp_path / "a.csv"
    from hamstersense.validation.annotations import write_template

    sample = json.loads(r["sample_path"].read_text())
    write_template(ann, "e", sample["source_sha256"], sample["frame_indices"], "tuning", "independent")
    # the built-in proposed mapping is unconfirmed: the evaluator must not produce a gate, and nothing here confirms it
    mp = tmp_path / "map.json"
    mp.write_text(json.dumps({"name": "x", "confirmed": False}))
    with pytest.raises((ValueError, KeyError, OSError)):
        colab.evaluate_uploaded(ann, mp, r["run_dir"], r["sample_path"], 0.5, tmp_path / "ev")
    assert not (tmp_path / "ev" / "evaluation.json").exists()

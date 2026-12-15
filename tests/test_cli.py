import csv
import json
import subprocess
import sys

from hamstersense import cli
from hamstersense.pose import dlc


def test_synthetic_demo_sampling_template_and_evaluate_flow(tmp_path, capsys):
    assert cli.main(["synthetic-demo", "--out", str(tmp_path / "d")]) == 0
    run = tmp_path / "d" / "run"
    assert (run / "pose.csv").is_file()
    idx = list(csv.DictReader(open(run / "review_frames" / "index.csv")))
    assert {r["sample_kind"] for r in idx} == {"model_informed"}

    # model-independent sample (declared from the clip only), then bound templates
    smp = tmp_path / "sample.json"
    assert cli.main(["sample-frames", "--video", str(tmp_path / "d" / "synthetic_clip.mp4"),
                     "--session-id", "synthetic-demo", "--n", "12", "--seed", "3", "--out", str(smp)]) == 0  # fmt: skip
    tpl = tmp_path / "tpl.csv"
    assert cli.main(["annotation-template", "--metadata", str(run / "metadata.json"), "--kind", "independent",
                     "--sample", str(smp), "--split", "heldout", "--out", str(tpl)]) == 0  # fmt: skip
    rows = list(csv.DictReader(open(tpl)))
    assert len(rows) == 12 * 5 and {r["sample_kind"] for r in rows} == {"independent"}
    assert len({r["source_sha256"] for r in rows}) == 1 and len(rows[0]["source_sha256"]) == 64
    tpl2 = tmp_path / "tpl2.csv"
    assert cli.main(["annotation-template", "--metadata", str(run / "metadata.json"), "--kind", "model_informed",
                     "--review-index", str(run / "review_frames" / "index.csv"), "--out", str(tpl2)]) == 0  # fmt: skip
    assert {r["sample_kind"] for r in csv.DictReader(open(tpl2))} == {"model_informed"}

    ev = tmp_path / "ev"
    assert cli.main(["evaluate", "--predictions", str(run / "pose.csv"), "--mapping", "synthetic", "--out", str(ev)]) == 0
    rep = json.loads((ev / "evaluation.json").read_text())
    assert rep["status"] == "NOT_EVALUATED" and "groups" not in rep and rep["scientific_validation_claimed"] is False
    md = (ev / "evaluation.md").read_text()
    assert "NOT_EVALUATED" in md and "Scientific validation is NOT claimed" in md
    assert cli.main(["evaluate", "--predictions", str(run / "pose.csv"), "--annotations", str(tpl), "--mapping",
                     "synthetic", "--out", str(ev)]) == 0  # fmt: skip
    assert json.loads((ev / "evaluation.json").read_text())["status"] == "NOT_EVALUATED"


def test_template_rejects_wrong_or_missing_inputs(tmp_path, capsys):
    assert cli.main(["synthetic-demo", "--out", str(tmp_path / "d")]) == 0
    run = tmp_path / "d" / "run"
    base = ["annotation-template", "--metadata", str(run / "metadata.json"), "--out", str(tmp_path / "t.csv")]
    assert cli.main(base + ["--kind", "independent"]) == 2  # no --sample
    assert "--sample is required" in capsys.readouterr().err
    assert cli.main(base + ["--kind", "model_informed"]) == 2  # no --review-index
    smp = tmp_path / "s.json"
    assert cli.main(["sample-frames", "--video", str(tmp_path / "d" / "synthetic_clip.mp4"), "--session-id", "other",
                     "--n", "5", "--seed", "1", "--out", str(smp)]) == 0  # fmt: skip
    assert cli.main(base + ["--kind", "independent", "--sample", str(smp)]) == 2  # session id differs
    assert "does not belong" in capsys.readouterr().err


def test_run_prints_detection_summary_not_success(synth_clip, tmp_path, capsys):
    out = tmp_path / "o"
    assert cli.main(["run", "--video", str(synth_clip), "--out", str(out), "--adapter", "synthetic",
                     "--camera-view", "top_down_fixed"]) == 0  # fmt: skip
    printed = json.loads(capsys.readouterr().out)
    ds = printed["detection_summary"]
    assert ds["outcome"] == "accepted_keypoints_present" and ds["frames_no_detection"] == 5
    assert ds["frames_total"] == 90 and "not evidence" in ds["note"]
    assert json.loads((out / "quality_summary.json").read_text())["detection_summary"] == ds


def test_evaluate_invalid_inputs_exit_code(tmp_path, capsys):
    bad = tmp_path / "ann.csv"
    bad.write_text("not,the,right,columns\n1,2,3,4\n")
    assert cli.main(["evaluate", "--predictions", str(tmp_path / "pose.csv"), "--annotations", str(bad),
                     "--mapping", "synthetic", "--out", str(tmp_path / "ev")]) == 2  # fmt: skip
    assert "unexpected annotation columns" in capsys.readouterr().err


def test_sample_frames_on_invalid_video(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 30)
    assert cli.main(["sample-frames", "--video", str(bad), "--seed", "1", "--out", str(tmp_path / "s.json")]) == 2


def test_run_invalid_video_exit_code(tmp_path, capsys):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"junk" * 40)
    rc = cli.main(["run", "--video", str(bad), "--out", str(tmp_path / "o"), "--adapter", "synthetic"])
    assert rc == 2 and "invalid input video" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_run_dlc_without_dependency_exit_code(synth_clip, tmp_path, monkeypatch, capsys):
    def boom(name):
        raise ImportError("no module")

    monkeypatch.setattr(dlc.importlib, "import_module", boom)
    rc = cli.main(["run", "--video", str(synth_clip), "--out", str(tmp_path / "o"),
                   "--adapter", "dlc-superanimal-topviewmouse", "--camera-view", "top_down_fixed",
                   "--weights-authorization", "academic-noncommercial"])  # fmt: skip
    assert rc == 3 and "hamstersense[dlc]" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()


def test_check_upstream_reports_inspection_only(monkeypatch, capsys):
    import types

    def fn(videos, superanimal_name, model_name, detector_name=None, dest_folder=None, max_individuals=10,
           create_labeled_video=True, device="auto"):
        pass

    fake = types.SimpleNamespace(__version__="3.0.3", video_inference_superanimal=fn)
    monkeypatch.setattr(dlc.importlib, "import_module", lambda n: fake)
    assert cli.main(["check-upstream"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["check_kind"] == "signature_inspection_only" and out["runtime_tested"] is False


def test_check_upstream_not_installed(monkeypatch):
    def boom(name):
        raise ImportError("no module")

    monkeypatch.setattr(dlc.importlib, "import_module", boom)
    assert cli.main(["check-upstream"]) == 3


def test_python_dash_m_entry():
    r = subprocess.run([sys.executable, "-m", "hamstersense", "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "not a diagnostic tool" in r.stdout


def test_run_dlc_refused_without_authorization(synth_clip, tmp_path, capsys):
    rc = cli.main(["run", "--video", str(synth_clip), "--out", str(tmp_path / "o"),
                   "--adapter", "dlc-superanimal-topviewmouse", "--camera-view", "top_down_fixed"])  # fmt: skip
    assert rc == 3 and "weights-license authorization" in capsys.readouterr().err
    assert not (tmp_path / "o").exists()

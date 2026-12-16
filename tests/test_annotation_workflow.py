"""Independent annotation workflow: frame export, separation from model-informed review, offline HTML tool.

Synthetic fixtures only (deterministic, generated at runtime). The HTML tool's JavaScript is exercised under Node
(pure functions, no DOM); the click/canvas UI itself is NOT browser-tested here (see docs/TESTING.md).
"""

import base64
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from hamstersense.annotate import definitions
from hamstersense.annotate.frames import export_independent_frames, frame_filename, read_manifest
from hamstersense.annotate.tool import build_annotation_tool, tool_config
from hamstersense.io.video import VideoReader
from hamstersense.pipeline import run_pipeline
from hamstersense.pose.synthetic import SyntheticAdapter, SyntheticSpec, truth_landmarks
from hamstersense.report.exports import read_pose_csv
from hamstersense.validation.annotations import ALL_LANDMARKS, ANNOTATION_COLUMNS, read_annotations, write_template
from hamstersense.validation.evaluate import evaluate
from hamstersense.validation.sampling import declare_sample

SID = "demo"


@pytest.fixture(scope="module")
def case(synth_clip, tmp_path_factory):
    d = tmp_path_factory.mktemp("indep")
    video = VideoReader(synth_clip)
    sample = declare_sample(video, SID, 20, 11)  # declared BEFORE the run (created_utc < started_utc)
    sp = d / "sample.json"
    sp.write_text(json.dumps(sample))
    run = d / "run"
    meta = run_pipeline(synth_clip, run, SyntheticAdapter(), camera_view="top_down_fixed", session_id=SID,
                        independent_sample=sp)  # fmt: skip
    frames = d / "independent_frames"
    manifest = export_independent_frames(synth_clip, sp, frames)
    return dict(dir=d, clip=synth_clip, sample=sample, sample_path=sp, run=run, meta=meta, frames=frames, manifest=manifest)


# ------------------------------------------------------------------ frame export
def test_every_declared_frame_exported_raw_with_hash_and_index(case):
    m, sample = case["manifest"], case["sample"]
    assert [f["frame_index"] for f in m["frames"]] == sorted(sample["frame_indices"])
    assert m["source_sha256"] == sample["source_sha256"] == VideoReader(case["clip"]).sha256
    assert m["session_id"] == SID and "no model predictions" in m["note"]
    decoded = {f.index: f.image for f in VideoReader(case["clip"]).frames() if f.index in set(sample["frame_indices"])}
    for f in m["frames"]:
        assert f["file"] == frame_filename(m["source_sha256"], f["frame_index"])
        png = cv2.imread(str(case["frames"] / f["file"]))
        assert np.array_equal(png, decoded[f["frame_index"]])  # raw decoded pixels, no overlay
    assert read_manifest(case["frames"])["frames"] == m["frames"]


def test_export_needs_no_model_output(case, tmp_path):
    # export from the video + sample alone: no run directory, no pose file exists anywhere near it
    out = tmp_path / "only_frames"
    export_independent_frames(case["clip"], case["sample_path"], out)
    assert sorted(p.name for p in out.iterdir() if p.suffix == ".csv") == []
    # architecture boundary: the annotation package never imports inference, report, dashboard or evaluation code
    import ast

    import hamstersense.annotate as pkg

    forbidden = ("hamstersense.pose", "hamstersense.report", "hamstersense.dashboard", "hamstersense.pipeline",
                 "hamstersense.validation.evaluate", "hamstersense.validation.mapping")  # fmt: skip
    for f in Path(pkg.__file__).parent.glob("*.py"):
        for node_ in ast.walk(ast.parse(f.read_text())):
            names = [a.name for a in node_.names] if isinstance(node_, ast.Import) else \
                    [node_.module] if isinstance(node_, ast.ImportFrom) and node_.module else []
            assert not [n for n in names if n.startswith(forbidden)], (f.name, names)


def test_export_stale_output_protection_and_mismatches(case, tmp_path):
    out = tmp_path / "f"
    export_independent_frames(case["clip"], case["sample_path"], out)
    (out / "frame_stale_000099.png").write_bytes(b"x")
    with pytest.raises(FileExistsError, match="not empty"):
        export_independent_frames(case["clip"], case["sample_path"], out)
    export_independent_frames(case["clip"], case["sample_path"], out, overwrite=True)
    assert not (out / "frame_stale_000099.png").exists()
    other = json.loads(case["sample_path"].read_text())
    other["source_sha256"] = "0" * 64
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="different source clip"):
        export_independent_frames(case["clip"], bad, tmp_path / "g")
    other = json.loads(case["sample_path"].read_text())
    other["n_frames_total"] = 10
    other["frame_indices"] = [1, 2]
    bad.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="frame count differs"):
        export_independent_frames(case["clip"], bad, tmp_path / "h")


def test_modified_frame_is_detected(case, tmp_path):
    out = tmp_path / "f"
    m = export_independent_frames(case["clip"], case["sample_path"], out)
    (out / m["frames"][0]["file"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="modified since export"):
        read_manifest(out)


# ------------------------------------------------------------------ strict separation of review kinds
def test_independent_and_model_informed_frames_are_disjoint(case):
    ind = set(case["sample"]["frame_indices"])
    review = {int(r["frame_index"]) for r in csv.DictReader(open(case["run"] / "review_frames" / "index.csv"))}
    assert review and not (review & ind)
    raw_png = {int(p.stem.split("_")[1]) for p in (case["run"] / "review_frames").glob("frame_*_raw.png")}
    assert raw_png == review
    exported = {f["frame_index"] for f in case["manifest"]["frames"]}
    assert exported == ind and not (exported & review)
    isp = case["meta"]["independent_sample"]
    assert isp["frames_excluded_from_model_informed_review"] and isp["keypoints_hidden_in_annotated_video"]


def _green_pixels(img):
    b, g, r = (img[..., i].astype(int) for i in range(3))
    return int(((g > 200) & (r < 90) & (b < 90)).sum())


def test_annotated_video_hides_predictions_on_independent_frames(case, tmp_path):
    ind = case["sample"]["frame_indices"]
    cap = cv2.VideoCapture(str(case["run"] / "annotated.mp4"))
    counts = {}
    i = 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        counts[i] = _green_pixels(img)
        i += 1
    cap.release()
    assert all(counts[f] == 0 for f in ind)
    shown = [i for i, n in counts.items() if n > 20 and i not in ind and not (30 <= i < 40 or 50 <= i < 55)]
    assert len(shown) > 30  # keypoints are drawn on non-independent frames
    # explicit reveal (only after annotating) draws them
    run2 = tmp_path / "revealed"
    run_pipeline(case["clip"], run2, SyntheticAdapter(), camera_view="top_down_fixed", session_id=SID,
                 independent_sample=case["sample_path"], reveal_independent_overlays=True)  # fmt: skip
    cap = cv2.VideoCapture(str(run2 / "annotated.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, ind[0])
    ok, img = cap.read()
    assert ok and _green_pixels(img) > 20
    assert json.loads((run2 / "metadata.json").read_text())["independent_sample"]["keypoints_hidden_in_annotated_video"] is False


def test_pipeline_rejects_foreign_sample(case, tmp_path):
    other = json.loads(case["sample_path"].read_text())
    other["session_id"] = "someone-else"
    p = tmp_path / "s.json"
    p.write_text(json.dumps(other))
    with pytest.raises(ValueError, match="does not belong"):
        run_pipeline(case["clip"], tmp_path / "o", SyntheticAdapter(), session_id=SID, independent_sample=p)
    assert not (tmp_path / "o").exists()


def test_overlap_between_kinds_is_rejected_by_the_reader(case, tmp_path):
    ind_frame = case["sample"]["frame_indices"][0]
    sha = case["sample"]["source_sha256"]
    a = tmp_path / "a.csv"
    row = lambda kind: ",".join(["1.0", SID, sha, "tuning", kind, str(ind_frame), "snout", "visible", "5", "6", "ann", ""])  # noqa: E731
    a.write_text(",".join(ANNOTATION_COLUMNS) + "\n" + row("independent") + "\n" + row("model_informed") + "\n")
    with pytest.raises(Exception, match="duplicate annotation key"):
        read_annotations(a)


# ------------------------------------------------------------------ HTML tool
def _tool(case, tmp_path, **kw):
    return build_annotation_tool(case["frames"], tmp_path / "tool.html", **kw)


def test_tool_is_self_contained_and_shows_definitions(case, tmp_path):
    html = _tool(case, tmp_path, max_embed_width=None).read_text()
    assert not re.search(r"""(src|href)\s*=\s*["']\s*(https?:)?//""", html)
    for bad in ("fetch(", "XMLHttpRequest", "@import", "<link", "WebSocket", "sendBeacon", "localStorage"):
        assert bad not in html
    for lm, text in definitions.DEFINITIONS.items():
        assert lm in html and text.split("(")[0].strip()[:30] in html
    assert "No model predictions are shown" in html and "PROPOSED, NOT CONFIRMED" in html
    assert "ANIMAL" in html and "Never guess" in html


def test_tool_embeds_exactly_the_raw_independent_frames_and_no_predictions(case, tmp_path):
    html = _tool(case, tmp_path, max_embed_width=None).read_text()
    cfg = json.loads(re.search(r'<script type="application/json" id="hs-config">(.*?)</script>', html, re.S).group(1))
    assert [f["frame_index"] for f in cfg["frames"]] == sorted(case["sample"]["frame_indices"])
    for f, e in zip(cfg["frames"], case["manifest"]["frames"]):
        assert base64.b64decode(f["data"].split(",", 1)[1]) == (case["frames"] / e["file"]).read_bytes()
    # nothing from the model run can be in the file: no confidence column, no pose coordinates
    assert "confidence" not in html and "likelihood" not in html.lower()
    poses = read_pose_csv(case["run"] / "pose.csv")
    sample_vals = {f"{r['x_px']:.3f}" for r in poses if r["frame_index"] in set(case["sample"]["frame_indices"]) and r["x_px"] is not None}
    assert sample_vals and not any(v in html for v in list(sample_vals)[:20])
    assert set(cfg) == {"schema_version", "session_id", "source_sha256", "columns", "status", "landmarks", "instructions", "frames"}


def test_downscaled_embedding_keeps_native_coordinates(case, tmp_path):
    html = _tool(case, tmp_path, max_embed_width=160).read_text()
    cfg = json.loads(re.search(r'<script type="application/json" id="hs-config">(.*?)</script>', html, re.S).group(1))
    f = cfg["frames"][0]
    img = cv2.imdecode(np.frombuffer(base64.b64decode(f["data"].split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[1] == 160 and (f["width"], f["height"]) == (320, 240)  # coordinates stay native
    assert "f.width / r.width" in html  # clicks are scaled to native pixels


def test_tool_definitions_match_landmark_doc():
    doc = (Path(__file__).resolve().parents[1] / "docs" / "LANDMARKS.md").read_text()
    for lm, text in definitions.DEFINITIONS.items():
        assert f"`{lm}`" in doc and text in doc, lm
    assert list(definitions.DEFINITIONS) == list(ALL_LANDMARKS)


# ------------------------------------------------------------------ CSV compatibility (JavaScript under Node)
node = shutil.which("node")


def _logic_src(case, tmp_path):
    html = _tool(case, tmp_path, max_embed_width=None).read_text()
    return re.search(r'<script id="hs-logic">(.*?)</script>', html, re.S).group(1)


def _node(logic, body):
    r = subprocess.run([node, "-e", logic + "\n" + body], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _cfg_for_js(case):
    cfg = tool_config(case["manifest"])
    return json.dumps(cfg)


@pytest.mark.skipif(node is None, reason="node not available: JS CSV logic NOT TESTED")
def test_tool_csv_is_compatible_with_the_existing_schema_and_evaluator(case, tmp_path):
    spec = SyntheticSpec()
    ann = {}
    for fidx in case["sample"]["frame_indices"]:
        t = truth_landmarks(spec, fidx)
        for lm in ALL_LANDMARKS:
            ann[f"{fidx}|{lm}"] = {"status": "visible", "x": round(t[lm][0], 2), "y": round(t[lm][1], 2)}
    first = case["sample"]["frame_indices"][0]
    ann[f"{first}|snout"] = {"status": "occluded"}
    ann[f"{first}|torso_center"] = {"status": "not_applicable"}
    body = f"""
      const cfg = {_cfg_for_js(case)}; const ann = {json.dumps(ann)};
      const v = HSLogic.validate(cfg, ann, {{annotator: 'ann, one', split: 'tuning'}});
      const csv = HSLogic.buildCsv(cfg, ann, {{annotator: 'ann, one', split: 'tuning'}});
      console.log(JSON.stringify({{v, csv}}));
    """
    out = json.loads(_node(_logic_src(case, tmp_path), body))
    assert out["v"]["errors"] == [] and out["v"]["warnings"] == [] and out["v"]["done"] == 100
    p = tmp_path / "from_tool.csv"
    p.write_text(out["csv"])
    assert next(csv.reader(open(p))) == ANNOTATION_COLUMNS  # same columns/order as write_template
    rows, blank = read_annotations(p)  # strict reader accepts it (quoted annotator id, occluded without coordinates)
    assert blank == 0 and len(rows) == 20 * 5
    assert {r["sample_kind"] for r in rows} == {"independent"} and {r["annotator"] for r in rows} == {"ann, one"}
    assert {r["source_sha256"] for r in rows} == {case["sample"]["source_sha256"]}
    assert next(r for r in rows if r["frame_index"] == first and r["landmark"] == "snout")["x_px"] is None
    # the existing evaluator integrity guards accept it and compute statistics (single clip => NOT_EVALUATED)
    rep = evaluate(p, [case["run"] / "pose.csv"], "synthetic", accept_threshold=0.5, data_origin="synthetic",
                   sample_paths=[case["sample_path"]])  # fmt: skip
    assert rep["status"] == "NOT_EVALUATED" and rep["inputs"]["declared_frames_unannotated"] == {}
    st = rep["groups"]["all"]["left_ear_base"]
    assert st["n_gt_visible"] == 20 and st["px_error_median"] is not None and st["px_error_median"] < 3.0


@pytest.mark.skipif(node is None, reason="node not available: JS CSV logic NOT TESTED")
def test_tool_validation_and_resume_roundtrip(case, tmp_path):
    logic = _logic_src(case, tmp_path)
    first = case["sample"]["frame_indices"][0]
    body = f"""
      const cfg = {_cfg_for_js(case)};
      const ann = {{}}; ann['{first}|snout'] = {{status:'visible', x: 12.345, y: 6}};
      const bad = {{}}; bad['{first}|snout'] = {{status:'visible', x: 9999, y: 6}};
      const res = {{
        noMeta: HSLogic.validate(cfg, ann, {{annotator:' ', split:''}}).errors,
        outside: HSLogic.validate(cfg, bad, {{annotator:'a', split:'heldout'}}).errors,
        partial: HSLogic.validate(cfg, ann, {{annotator:'a', split:'heldout'}}),
      }};
      const csv = HSLogic.buildCsv(cfg, ann, {{annotator:'a', split:'heldout'}});
      const back = HSLogic.importCsv(cfg, csv);
      res.roundtrip = back; res.csv = csv;
      let thrown = [];
      for (const mut of [csv.replace(cfg.source_sha256, '0'.repeat(64)), csv.replace('independent','model_informed'),
                         csv.replace('visible','maybe'), 'a,b\\n1,2\\n']) {{
        try {{ HSLogic.importCsv(cfg, mut); thrown.push(false); }} catch (e) {{ thrown.push(true); }}
      }}
      res.thrown = thrown;
      console.log(JSON.stringify(res));
    """
    res = json.loads(_node(logic, body))
    assert len(res["noMeta"]) == 2 and any("annotator" in e for e in res["noMeta"])
    assert any("outside the frame" in e for e in res["outside"])
    assert res["partial"]["errors"] == [] and res["partial"]["done"] == 1 and len(res["partial"]["warnings"]) == 1
    assert res["roundtrip"]["ann"][f"{first}|snout"] == {"status": "visible", "x": 12.35, "y": 6}
    assert res["roundtrip"]["annotator"] == "a" and res["roundtrip"]["split"] == "heldout"
    assert res["thrown"] == [True, True, True, True]
    p = tmp_path / "partial.csv"
    p.write_text(res["csv"])
    rows, blank = read_annotations(p)  # partial exports stay readable: blank rows are ignored by the reader
    assert len(rows) == 1 and blank == 99


@pytest.mark.skipif(node is None, reason="node not available: JS CSV logic NOT TESTED")
def test_python_template_can_be_resumed_in_the_tool(case, tmp_path):
    t = tmp_path / "tpl.csv"
    write_template(t, SID, case["sample"]["source_sha256"], case["sample"]["frame_indices"], "tuning", "independent")
    body = f"""
      const cfg = {_cfg_for_js(case)};
      const r = HSLogic.importCsv(cfg, {json.dumps(t.read_text())});
      console.log(JSON.stringify({{n: Object.keys(r.ann).length, split: r.split}}));
    """
    assert json.loads(_node(_logic_src(case, tmp_path), body)) == {"n": 0, "split": "tuning"}

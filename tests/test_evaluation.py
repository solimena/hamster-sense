import csv
import json

import pytest

from evalkit import GT, W, build, sha_of, three_clips, write_mapping
from hamstersense.validation.annotations import (
    ANNOTATION_COLUMNS,
    CORE_LANDMARKS,
    AnnotationError,
    read_annotations,
    write_template,
)
from hamstersense.validation.evaluate import (
    GATE_MET,
    GATE_NOT_MET,
    NOT_EVALUATED,
    EvaluationInputError,
    evaluate,
)

REAL = dict(accept_threshold=0.5, data_origin="real")


def ev(tmp_path, a, poses, samples, mapping=None, **kw):
    return evaluate(a, poses, mapping or write_mapping(tmp_path), sample_paths=samples, **{**REAL, **kw})


# ---------------------------------------------------------------- no annotations / templates
def test_no_annotations_is_not_evaluated(tmp_path):
    rep = evaluate(None, [], "synthetic")
    assert rep["status"] == NOT_EVALUATED and "groups" not in rep and rep["reasons"]
    assert rep["scientific_validation_claimed"] is False


def test_blank_template_is_not_evaluated(tmp_path):
    t = tmp_path / "t.csv"
    assert write_template(t, "s1", sha_of("s1"), [3, 7]) == 2 * 5
    rows, blank = read_annotations(t)
    assert rows == [] and blank == 10
    assert evaluate(t, [], "synthetic")["status"] == NOT_EVALUATED


# ---------------------------------------------------------------- strict annotation validation
def _ann_line(**o):
    d = dict(schema_version="1.0", session_id="s", source_sha256=sha_of("s"), split="tuning", sample_kind="independent",
             frame_index="0", landmark="snout", status="visible", x_px="1", y_px="2", annotator="a", notes="")  # fmt: skip
    d.update(o)
    return ",".join(str(d[c]) for c in ANNOTATION_COLUMNS)


def _write(tmp_path, *lines, header=None):
    p = tmp_path / "a.csv"
    p.write_text(",".join(header or ANNOTATION_COLUMNS) + "\n" + "\n".join(lines) + "\n")
    return p


@pytest.mark.parametrize("kw,msg", [
    (dict(status="maybe"), "status must be"),
    (dict(x_px=""), "needs x_px"),
    (dict(status="occluded"), "do not guess"),
    (dict(x_px="nan"), "not finite"),
    (dict(y_px="inf"), "not finite"),
    (dict(x_px="abc"), "not a number"),
    (dict(landmark="tail_tip"), "unknown landmark"),
    (dict(split="test"), "split"),
    (dict(sample_kind="random"), "sample_kind"),
    (dict(source_sha256="abc"), "SHA-256"),
    (dict(annotator=""), "annotator is required"),
    (dict(schema_version="0.9"), "schema_version"),
    (dict(frame_index="-1"), "frame_index"),
    (dict(frame_index="x"), "frame_index"),
])  # fmt: skip
def test_annotation_rejections(tmp_path, kw, msg):
    with pytest.raises(AnnotationError, match=msg):
        read_annotations(_write(tmp_path, _ann_line(**kw)))


def test_annotation_malformed_schema_and_duplicates(tmp_path):
    with pytest.raises(AnnotationError, match="columns"):
        read_annotations(_write(tmp_path, "x", header=["a", "b"]))
    with pytest.raises(AnnotationError, match="duplicate annotation key"):
        read_annotations(_write(tmp_path, _ann_line(), _ann_line(x_px="5")))


def test_annotation_leakage_same_session_in_two_splits(tmp_path):
    with pytest.raises(AnnotationError, match="several splits"):
        read_annotations(_write(tmp_path, _ann_line(), _ann_line(frame_index="1", split="heldout")))


def test_annotation_duplicate_source_clip_under_two_sessions(tmp_path):
    with pytest.raises(AnnotationError, match="several sessions"):
        read_annotations(_write(tmp_path, _ann_line(), _ann_line(session_id="other", split="heldout")))


def test_evaluate_wraps_annotation_errors(tmp_path):
    with pytest.raises(EvaluationInputError, match="duplicate annotation key"):
        evaluate(_write(tmp_path, _ann_line(), _ann_line()), [], "synthetic")


# ---------------------------------------------------------------- leakage across prediction/annotation sources
def test_same_source_hash_in_tuning_and_heldout_is_rejected(tmp_path):
    a, poses, samples = build(tmp_path, {
        "t1": dict(split="tuning", frames=20, err_px=1, conf=0.9, sha=sha_of("same")),
        "h1": dict(split="heldout", frames=20, err_px=1, conf=0.9, sha=sha_of("same"))})  # fmt: skip
    with pytest.raises(EvaluationInputError, match="several sessions|duplicate source clip"):
        ev(tmp_path, a, poses, samples)


def test_duplicate_source_clip_in_predictions_even_if_unannotated(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    extra, ep, _ = build(tmp_path / "x", {"dup": dict(split="tuning", frames=3, err_px=1, conf=0.9, sha=sha_of("t1"))})
    with pytest.raises(EvaluationInputError, match="duplicate source clip"):
        ev(tmp_path, a, poses + ep, samples)


def test_annotation_hash_must_match_predicted_clip(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    a.write_text(a.read_text().replace(sha_of("h1"), sha_of("other")))
    with pytest.raises(EvaluationInputError, match="source hash differs"):
        ev(tmp_path, a, poses, samples)


def test_unpredicted_annotated_session_and_duplicate_runs(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    with pytest.raises(EvaluationInputError, match="no prediction run"):
        ev(tmp_path, a, poses[:2], samples)
    with pytest.raises(EvaluationInputError, match="duplicate prediction runs"):
        ev(tmp_path, a, poses + [poses[0]], samples)


# ---------------------------------------------------------------- invalid prediction/annotation values
def _edit_pose(path, fn):
    rows = list(csv.reader(open(path)))
    fn(rows)
    csv.writer(open(path, "w", newline="")).writerows(rows)


@pytest.mark.parametrize("edit,msg", [
    (lambda r: r[1].__setitem__(5, "nan"), "not finite"),
    (lambda r: r[1].__setitem__(5, "abc"), "not a number"),
    (lambda r: r[1].__setitem__(7, "1.5"), "outside \\[0, 1\\]"),
    (lambda r: r[1].__setitem__(5, "9999"), "outside the frame"),
    (lambda r: r[1].__setitem__(8, "weird"), "unknown status"),
    (lambda r: r[1].__setitem__(8, "low_confidence"), "valid=true requires status ok"),
    (lambda r: r.append(list(r[1])), "duplicate key"),
    (lambda r: r[1].__setitem__(0, "9.0"), "schema_version"),
    (lambda r: r[0].__setitem__(0, "bogus"), "columns"),
    (lambda r: r[1].__setitem__(6, ""), "both be set or both empty"),
])  # fmt: skip
def test_invalid_prediction_inputs_rejected(tmp_path, edit, msg):
    a, poses, samples = three_clips(tmp_path)
    _edit_pose(poses[0], edit)
    with pytest.raises(EvaluationInputError, match=msg):
        ev(tmp_path, a, poses, samples)


def test_missing_or_malformed_metadata_and_mismatches(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    meta = poses[0].with_name("metadata.json")
    good = meta.read_text()
    meta.write_text("{}")
    with pytest.raises(EvaluationInputError, match="malformed metadata"):
        ev(tmp_path, a, poses, samples)
    meta.write_text(good.replace('"t1"', '"zzz"', 1))
    with pytest.raises(EvaluationInputError, match="disagree with metadata"):
        ev(tmp_path, a, poses, samples)
    meta.unlink()
    with pytest.raises(EvaluationInputError, match="metadata.json must sit next"):
        ev(tmp_path, a, poses, samples)


def test_annotation_outside_frame_or_beyond_frame_count(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    txt = a.read_text()
    bad = tmp_path / "bad_xy.csv"
    bad.write_text(txt.replace(",100,100,annotator1", f",{W + 5},100,annotator1", 1))
    with pytest.raises(EvaluationInputError, match="outside the frame"):
        ev(tmp_path, bad, poses, samples)
    bad2 = tmp_path / "bad_frame.csv"
    bad2.write_text(txt.replace(",0,snout,", ",500,snout,", 1))
    with pytest.raises(EvaluationInputError, match=">= frame count"):
        ev(tmp_path, bad2, poses, samples)


def test_mixed_models_and_unmappable_targets(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    other = tmp_path / "h1" / "metadata.json"
    other.write_text(other.read_text().replace("test-model", "other-model"))
    pose = poses[2]
    pose.write_text(pose.read_text().replace("test-model", "other-model"))
    with pytest.raises(EvaluationInputError, match="several models"):
        ev(tmp_path, a, poses, samples)
    a, poses, samples = three_clips(tmp_path / "y")
    with pytest.raises(EvaluationInputError, match="not native landmarks"):
        evaluate(a, poses, "dlc-topviewmouse", sample_paths=samples, **REAL)


# ---------------------------------------------------------------- exact statistics
def test_exact_statistics_and_absent_counts_as_failure(tmp_path):
    a, poses, samples = build(tmp_path, {"s": dict(split="tuning", frames=4, err_px=3, conf=0.9, dropped={3})})
    rep = evaluate(a, poses, write_mapping(tmp_path), sample_paths=samples, **REAL)
    st = rep["groups"]["all"]["snout"]
    assert st["n_gt_visible"] == 4 and st["n_accepted_on_visible"] == 3 and st["coverage"] == 0.75
    assert st["px_error_median"] == 3.0 and st["norm_error_median"] == pytest.approx(0.05)
    assert st["n_norm_eligible"] == 4 and st["n_norm_eligible_accepted"] == 3
    assert st["within_norm_fraction_of_eligible"] == 0.75  # absent prediction counts as a failure
    assert rep["status"] == NOT_EVALUATED
    assert rep["inputs"]["body_length_denominator"].startswith("per-frame manual")


def test_missing_denominator_stays_unknown_and_is_counted(tmp_path):
    a, poses, samples = build(tmp_path, {"s": dict(split="tuning", frames=4, err_px=3, conf=0.9, tail_visible={0, 1})})
    st = evaluate(a, poses, write_mapping(tmp_path), sample_paths=samples, **REAL)["groups"]["all"]["torso_center"]
    assert st["n_gt_visible"] == 4 and st["n_norm_eligible"] == 2 and st["norm_eligible_fraction"] == 0.5
    assert st["n_norm_eligible_accepted"] == 2
    assert st["px_error_median"] == 3.0  # pixel error still available; normalized only where eligible
    assert st["within_norm_fraction_of_eligible"] == 1.0


def test_false_positives_on_occluded(tmp_path):
    a, poses, samples = build(tmp_path, {"s": dict(split="tuning", frames=2, err_px=0, conf=0.9)})
    out = []
    for ln in a.read_text().splitlines():
        c = ln.split(",")
        if c[5] == "1" and c[6] == "snout":
            c[7], c[8], c[9] = "occluded", "", ""
        out.append(",".join(c))
    a.write_text("\n".join(out) + "\n")
    st = evaluate(a, poses, write_mapping(tmp_path), sample_paths=samples, **REAL)["groups"]["all"]["snout"]
    assert st["n_nonvisible_gt"] == 1 and st["false_positive_on_nonvisible"] == 1.0 and st["n_gt_visible"] == 1


def test_confidence_sweep_is_monotonic(tmp_path):
    a, poses, samples = build(tmp_path, {"s": dict(split="tuning", frames=3, err_px=1, conf=0.45)})
    rep = evaluate(a, poses, write_mapping(tmp_path), sample_paths=samples, data_origin="real")
    sw = rep["sweep"]["all"]["snout"]
    cov = [r["coverage"] for r in sw]
    assert cov == sorted(cov, reverse=True) and cov[4] == 1.0 and cov[5] == 0.0
    assert [r["threshold"] for r in sw] == [round(0.1 * k, 1) for k in range(10)]


# ---------------------------------------------------------------- gate
def test_gate_met_and_not_met(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == GATE_MET, rep["reasons"]
    assert set(rep["gate_per_landmark"]) == set(CORE_LANDMARKS)
    assert rep["scientific_validation_claimed"] is False and "gate_caveat" in rep
    assert "independent second-annotator agreement is not assessed by this tool" in rep["claim_blockers"]
    sub = tmp_path / "x"
    a2, p2, s2 = three_clips(sub, held=dict(err_px=8))  # 8/60 = 0.133 > 0.10
    assert ev(sub, a2, p2, s2)["status"] == GATE_NOT_MET


def test_gate_not_met_on_low_coverage(tmp_path):
    a, poses, samples = three_clips(tmp_path, held=dict(dropped=set(range(0, 10))))
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == GATE_NOT_MET and not rep["gate_per_landmark"]["snout"]["coverage_ok"]


def test_gate_uses_unrounded_statistics(tmp_path):
    # pred x rounded to 3 decimals in the CSV: 6.002/60 = 0.100033 -> displays as 0.1 but exceeds 0.10
    a, poses, samples = three_clips(tmp_path, held=dict(err_px=6.002))
    rep = ev(tmp_path, a, poses, samples)
    assert rep["groups"]["split:heldout"]["snout"]["norm_error_median"] == 0.1  # rounded display
    assert rep["status"] == GATE_NOT_MET and not rep["gate_per_landmark"]["snout"]["median_norm_error_ok"]


def test_gate_ignores_tuning_data(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    base = ev(tmp_path, a, poses, samples)["gate_per_landmark"]
    sub = tmp_path / "y"
    a2, p2, s2 = three_clips(sub, tune=dict(err_px=40))
    assert ev(sub, a2, p2, s2)["gate_per_landmark"] == base


@pytest.mark.parametrize("kw,needle", [
    (dict(data_origin="synthetic"), "data_origin is 'synthetic'"),
    (dict(data_origin="unspecified"), "data_origin is 'unspecified'"),
    (dict(accept_threshold=None), "accept_threshold not provided"),
])  # fmt: skip
def test_provenance_and_threshold_block_any_gate_result(tmp_path, kw, needle):
    a, poses, samples = three_clips(tmp_path)
    rep = ev(tmp_path, a, poses, samples, **kw)
    assert rep["status"] == NOT_EVALUATED and any(needle in r for r in rep["reasons"])
    assert "gate_per_landmark" not in rep and "gate_dry_run_NOT_A_RESULT" in rep


def test_synthetic_model_cannot_produce_scientific_gate(tmp_path):
    sub = tmp_path / "s"
    a2, p2, s2 = build(sub, {"t1": dict(split="tuning", frames=20, err_px=1, conf=0.9),
                             "t2": dict(split="tuning", frames=20, err_px=1, conf=0.9),
                             "h1": dict(split="heldout", frames=20, err_px=1, conf=0.9)},
                       scientific=False, model_id="synthetic-replay-v1")  # fmt: skip
    rep = ev(sub, a2, p2, s2)
    assert rep["status"] == NOT_EVALUATED and "synthetic data" in rep["warnings"][0]
    assert any("not from a scientific model" in r for r in rep["reasons"])


def test_unconfirmed_mapping_blocks_gate(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    rep = ev(tmp_path, a, poses, samples, mapping=write_mapping(tmp_path, confirmed=False))
    assert rep["status"] == NOT_EVALUATED and any("not confirmed by a human" in r for r in rep["reasons"])
    assert rep["landmark_mapping"]["confirmed"] is False


def test_sparse_denominators_are_not_evaluated_not_failed(tmp_path):
    # perfect, fully covered held-out predictions but tail_base occluded everywhere (Codex P2 repro)
    a, poses, samples = three_clips(tmp_path, held=dict(tail_visible=set()))
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == NOT_EVALUATED
    assert any("valid body-length denominator" in r for r in rep["reasons"])
    assert "gate_per_landmark" not in rep and "gate_dry_run_NOT_A_RESULT" not in rep
    assert rep["groups"]["split:heldout"]["snout"]["n_norm_eligible"] == 0


def test_too_few_heldout_reference_points(tmp_path):
    a, poses, samples = three_clips(tmp_path, held=dict(frames=10))
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == NOT_EVALUATED and any("only 10 visible held-out" in r for r in rep["reasons"])


def test_requires_tuning_heldout_and_pilot_sizes(tmp_path):
    a, poses, samples = build(tmp_path, {"h1": dict(split="heldout", frames=20, err_px=1, conf=0.9),
                                         "h2": dict(split="heldout", frames=20, err_px=1, conf=0.9),
                                         "h3": dict(split="heldout", frames=20, err_px=1, conf=0.9)})  # fmt: skip
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == NOT_EVALUATED and any("no tuning clip" in r for r in rep["reasons"])
    sub = tmp_path / "z"
    a, poses, samples = build(sub, {"t1": dict(split="tuning", frames=20, err_px=1, conf=0.9),
                                    "h1": dict(split="heldout", frames=20, err_px=1, conf=0.9)})  # fmt: skip
    rep = ev(sub, a, poses, samples)
    assert any("fewer than 3 annotated clips" in r for r in rep["reasons"])
    assert any("fewer than 60 independent" in r for r in rep["reasons"])


# ---------------------------------------------------------------- independent vs model-informed samples
def test_missing_or_late_sample_declaration_blocks_gate(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    rep = ev(tmp_path, a, poses, samples[:2])
    assert rep["status"] == NOT_EVALUATED and any("no declared sample JSON" in r for r in rep["reasons"])
    sub = tmp_path / "late"
    a2, p2, s2 = three_clips(sub, held=dict(sample_created="2026-06-01T00:00:00+00:00"))
    rep = ev(sub, a2, p2, s2)
    assert rep["status"] == NOT_EVALUATED and any("not predeclared" in r for r in rep["reasons"])


def test_cherry_picked_annotations_outside_declared_sample_rejected(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    s = json.loads(samples[2].read_text())
    s["frame_indices"] = list(range(10))
    samples[2].write_text(json.dumps(s))
    with pytest.raises(EvaluationInputError, match="outside the declared sample"):
        ev(tmp_path, a, poses, samples)


def test_dropping_declared_frames_blocks_gate(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    lines = a.read_text().splitlines()
    a.write_text("\n".join(l for l in lines if not (l.split(",")[1] == "h1" and l.split(",")[5] == "3")) + "\n")
    rep = ev(tmp_path, a, poses, samples)
    assert rep["status"] == NOT_EVALUATED and rep["inputs"]["declared_frames_unannotated"]["h1"] == [3]


def test_sample_for_other_clip_rejected(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    s = json.loads(samples[2].read_text())
    s["source_sha256"] = sha_of("elsewhere")
    samples[2].write_text(json.dumps(s))
    with pytest.raises(EvaluationInputError, match="different source clip"):
        ev(tmp_path, a, poses, samples)


def test_model_informed_review_is_separate_and_never_gated(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    base = ev(tmp_path, a, poses, samples)
    sub = tmp_path / "mi"
    a2, p2, s2 = build(sub, {
        "t1": dict(split="tuning", frames=20, err_px=1, conf=0.9),
        "t2": dict(split="tuning", frames=20, err_px=1, conf=0.9),
        "h1": dict(split="heldout", frames=20, err_px=2, conf=0.9),
        "h2": dict(split="heldout", frames=15, err_px=30, conf=0.9, kind="model_informed")})  # fmt: skip
    rep = ev(sub, a2, p2, s2)
    assert rep["status"] == GATE_MET and rep["gate_per_landmark"] == base["gate_per_landmark"]
    mi = rep["model_informed_review"]["all"]["snout"]
    assert mi["n_gt_visible"] == 15 and mi["px_error_median"] == 30.0
    assert "h2" not in rep["inputs"]["independent_sessions"]
    assert rep["inputs"]["independent_annotated_frames"] == 60


def test_all_prediction_hashes_are_recorded(tmp_path):
    a, poses, samples = three_clips(tmp_path)
    recs = ev(tmp_path, a, poses, samples)["inputs"]["predictions"]
    assert len(recs) == 3 and len({r["path"] for r in recs}) == 3 and len({r["sha256"] for r in recs}) == 3
    assert all(len(r["source_sha256"]) == 64 for r in recs)


def test_data_origin_and_threshold_arguments_validated(tmp_path):
    with pytest.raises(ValueError, match="data_origin"):
        evaluate(None, [], "synthetic", data_origin="maybe")
    with pytest.raises(ValueError, match="accept_threshold"):
        evaluate(None, [], "synthetic", accept_threshold=2.0)
    with pytest.raises(ValueError, match="unknown mapping"):
        evaluate(None, [], "nope")

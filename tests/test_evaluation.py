import csv
import json

import pytest

from hamstersense.pose.protocol import FramePrediction, RawKeypoint
from hamstersense.pose.synthetic import SYNTHETIC_LANDMARKS, SyntheticAdapter
from hamstersense.report.exports import build_pose_rows, write_pose_csv
from hamstersense.validation.annotations import (
    ANNOTATION_COLUMNS,
    CORE_LANDMARKS,
    read_annotations,
    write_template,
)
from hamstersense.validation.evaluate import NOT_EVALUATED, evaluate

BL = 60.0  # snout (100,100) -> tail_base (100,160)
GT = {"snout": (100, 100), "left_ear": (90, 110), "right_ear": (110, 110), "torso_center": (100, 130),
      "tail_base": (100, 160)}  # fmt: skip


def write_case(tmp, sessions, name="case"):
    """sessions: {sid: dict(split, frames, err_px, conf, dropped=set(frame idx w/o prediction))}"""
    arows, poses = [], []
    for sid, cfg in sessions.items():
        preds = []
        for f in range(cfg["frames"]):
            kps = {}
            for lm, (x, y) in GT.items():
                if f in cfg.get("dropped", ()):
                    kps[lm] = RawKeypoint(None, None, None)
                else:
                    kps[lm] = RawKeypoint(x + cfg["err_px"], y, cfg["conf"])
                arows.append([ "1.0", sid, cfg["split"], f, lm, "visible", x, y, "tester", ""])
            preds.append(FramePrediction(f, True, kps))
        rows = build_pose_rows(sid, [i / 30 for i in range(cfg["frames"])], preds, SyntheticAdapter().info(),
                               "top_down_fixed", 0.5)  # fmt: skip
        p = tmp / f"{name}_{sid}.csv"
        write_pose_csv(p, rows)
        poses.append(p)
    a = tmp / f"{name}_ann.csv"
    with open(a, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(ANNOTATION_COLUMNS)
        w.writerows(arows)
    return a, poses


def test_no_annotations_is_not_evaluated(tmp_path):
    a, poses = write_case(tmp_path, {"s": dict(split="heldout", frames=2, err_px=1, conf=0.9)})
    rep = evaluate(None, poses, "synthetic")
    assert rep["status"] == NOT_EVALUATED and "groups" not in rep and rep["reasons"]


def test_template_is_blank_and_ignored(tmp_path):
    t = tmp_path / "t.csv"
    assert write_template(t, "s1", [3, 7]) == 2 * 5
    rows, blank = read_annotations(t)
    assert rows == [] and blank == 10
    rep = evaluate(t, [], "synthetic")
    assert rep["status"] == NOT_EVALUATED and "groups" not in rep


def test_annotation_validation(tmp_path):
    def one(status, x="", y="", split="tuning", lm="snout"):
        p = tmp_path / "a.csv"
        p.write_text(",".join(ANNOTATION_COLUMNS) + f"\n1.0,s,{split},0,{lm},{status},{x},{y},me,\n")
        return p

    with pytest.raises(ValueError, match="needs x_px"):
        read_annotations(one("visible"))
    with pytest.raises(ValueError, match="do not guess"):
        read_annotations(one("occluded", "1", "2"))
    with pytest.raises(ValueError, match="status must be"):
        read_annotations(one("maybe"))
    with pytest.raises(ValueError, match="unknown landmark"):
        read_annotations(one("visible", "1", "2", lm="tail_tip"))
    with pytest.raises(ValueError, match="split"):
        read_annotations(one("visible", "1", "2", split="test"))
    assert read_annotations(one("occluded"))[0][0]["x_px"] is None


def test_exact_statistics(tmp_path):
    a, poses = write_case(tmp_path, {"s": dict(split="tuning", frames=4, err_px=3, conf=0.9, dropped={3})})
    rep = evaluate(a, poses, "synthetic", accept_threshold=0.5)
    st = rep["groups"]["all"]["snout"]
    assert st["n_gt_visible"] == 4 and st["n_accepted_on_visible"] == 3
    assert st["coverage"] == 0.75 and st["missingness"] == 0.25
    assert st["px_error_median"] == 3.0 and st["px_error_p90"] == 3.0
    assert st["norm_error_median"] == pytest.approx(0.05) and st["n_with_body_length"] == 3
    assert st["within_norm_threshold_fraction_of_visible"] == 0.75  # missing counts as failure
    assert rep["status"] == NOT_EVALUATED  # single clip, 4 frames, no held-out
    assert rep["inputs"]["body_length_denominator"].startswith("per-frame manual")


def test_false_positives_on_occluded(tmp_path):
    a, poses = write_case(tmp_path, {"s": dict(split="tuning", frames=2, err_px=0, conf=0.9)})
    lines = a.read_text().splitlines()
    out = [lines[0]]
    for ln in lines[1:]:
        c = ln.split(",")
        if c[3] == "1" and c[4] == "snout":
            c[5], c[6], c[7] = "occluded", "", ""  # annotator says occluded, model still confident
        out.append(",".join(c))
    a.write_text("\n".join(out) + "\n")
    rep = evaluate(a, poses, "synthetic", accept_threshold=0.5)
    st = rep["groups"]["all"]["snout"]
    assert st["n_nonvisible_gt"] == 1 and st["false_positive_on_nonvisible"] == 1.0
    assert st["n_gt_visible"] == 1
    # body length unknown on the occluded-snout frame -> its norm error is not fabricated
    assert rep["groups"]["all"]["torso_center"]["n_with_body_length"] == 1


def test_confidence_sweep_is_monotonic(tmp_path):
    a, poses = write_case(tmp_path, {"s": dict(split="tuning", frames=3, err_px=1, conf=0.45)})
    rep = evaluate(a, poses, "synthetic")
    cov = [r["coverage"] for r in rep["sweep"]["all"]["snout"]]
    assert cov == sorted(cov, reverse=True)
    assert cov[4] == 1.0 and cov[5] == 0.0  # 0.45 accepted at 0.4, rejected at 0.5
    assert [r["threshold"] for r in rep["sweep"]["all"]["snout"]] == [round(0.1 * k, 1) for k in range(10)]


def three_clips(tmp, held_err=2, held_conf=0.9, held_dropped=()):
    return write_case(tmp, {
        "t1": dict(split="tuning", frames=20, err_px=1, conf=0.9),
        "t2": dict(split="tuning", frames=20, err_px=1, conf=0.9),
        "h1": dict(split="heldout", frames=20, err_px=held_err, conf=held_conf, dropped=set(held_dropped)),
    })  # fmt: skip


def test_gate_pass_fail_and_not_evaluated(tmp_path):
    a, poses = three_clips(tmp_path)
    rep = evaluate(a, poses, "synthetic", accept_threshold=0.5)
    assert rep["status"] == "PASS" and all(v["pass"] for v in rep["gate_per_landmark"].values())
    assert set(rep["gate_per_landmark"]) == set(CORE_LANDMARKS)
    # no threshold supplied -> never evaluated (cannot tune on held-out)
    assert evaluate(a, poses, "synthetic")["status"] == NOT_EVALUATED
    # high error: 8 px / 60 = 0.133 > 0.10
    sub = tmp_path / "x"
    sub.mkdir()
    a2, p2 = three_clips(sub, held_err=8)
    assert evaluate(a2, p2, "synthetic", accept_threshold=0.5)["status"] == "FAIL"


def test_gate_fails_on_low_coverage(tmp_path):
    a, poses = three_clips(tmp_path, held_dropped=range(0, 10))
    rep = evaluate(a, poses, "synthetic", accept_threshold=0.5)
    assert rep["status"] == "FAIL" and not rep["gate_per_landmark"]["snout"]["coverage_ok"]


def test_gate_not_evaluated_when_pilot_target_unmet(tmp_path):
    a, poses = write_case(tmp_path, {
        "t1": dict(split="tuning", frames=20, err_px=1, conf=0.9),
        "h1": dict(split="heldout", frames=20, err_px=1, conf=0.9)})  # fmt: skip
    rep = evaluate(a, poses, "synthetic", accept_threshold=0.5)
    assert rep["status"] == NOT_EVALUATED
    assert any("fewer than 3 annotated clips" in r for r in rep["reasons"])
    assert any("fewer than 60" in r for r in rep["reasons"])


def test_gate_ignores_tuning_data(tmp_path):
    a, poses = three_clips(tmp_path)
    base = evaluate(a, poses, "synthetic", accept_threshold=0.5)["gate_per_landmark"]
    d = tmp_path / "y"
    d.mkdir()
    a2, p2 = write_case(d, {
        "t1": dict(split="tuning", frames=20, err_px=40, conf=0.9),
        "t2": dict(split="tuning", frames=20, err_px=40, conf=0.9),
        "h1": dict(split="heldout", frames=20, err_px=2, conf=0.9)})  # fmt: skip
    assert evaluate(a2, p2, "synthetic", accept_threshold=0.5)["gate_per_landmark"] == base


def test_synthetic_results_are_labelled_and_models_not_mixed(tmp_path):
    a, poses = three_clips(tmp_path)
    assert "synthetic data" in evaluate(a, poses, "synthetic", accept_threshold=0.5)["warnings"][0]
    text = poses[0].read_text().replace("synthetic-replay-v1", "other-model")
    other = tmp_path / "other.csv"
    other.write_text(text)
    with pytest.raises(ValueError, match="several models"):
        evaluate(a, poses + [other], "synthetic")


def test_unknown_mapping(tmp_path):
    with pytest.raises(ValueError, match="unknown mapping"):
        evaluate(None, [], "nope")


def test_dlc_mapping_is_flagged_unconfirmed():
    from hamstersense.validation.mapping import MAPPINGS

    assert MAPPINGS["dlc-topviewmouse"]["status"].startswith("proposed_unconfirmed")

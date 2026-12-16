"""Command line entry point: ``hamstersense`` or ``python -m hamstersense``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from hamstersense.io.video import VideoError
from hamstersense.pipeline import DEFAULT_CONFIDENCE_THRESHOLD, run_pipeline
from hamstersense.pose.dlc import AUTHORIZATION_BASES
from hamstersense.pose.protocol import AdapterUnavailable
from hamstersense.schema import DECLARABLE_VIEWS

EXIT_OK, EXIT_INPUT, EXIT_ADAPTER = 0, 2, 3


def _adapter(name: str, device: str, allow_untested: bool, authorization: str | None = None):
    if name == "synthetic":
        from hamstersense.pose.synthetic import SyntheticAdapter

        return SyntheticAdapter()
    from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse

    return DLCSuperAnimalTopViewMouse(device=device, allow_untested_version=allow_untested,
                                      weights_authorization=authorization)


def _cmd_run(a) -> int:
    try:
        meta = run_pipeline(
            a.video, a.out, _adapter(a.adapter, a.device, a.allow_untested_dlc_version, a.weights_authorization),
            camera_view=a.camera_view, session_id=a.session_id, confidence_threshold=a.confidence_threshold,
            review_frames_n=a.review_frames, independent_sample=a.independent_sample,
            reveal_independent_overlays=a.reveal_independent_overlays,
        )  # fmt: skip
    except VideoError as e:
        print(f"error: invalid input video: {e}", file=sys.stderr)
        return EXIT_INPUT
    except AdapterUnavailable as e:
        print(f"error: pose adapter unavailable: {e}", file=sys.stderr)
        return EXIT_ADAPTER
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    summary = json.loads((Path(a.out) / "quality_summary.json").read_text())["detection_summary"]
    print(json.dumps({"session_id": meta["session_id"], "out": str(a.out), "model": meta["model"]["model_id"],
                      "is_scientific_inference": meta["model"]["is_scientific_inference"],
                      "detection_summary": summary}, indent=2))  # fmt: skip
    return EXIT_OK


def _cmd_synthetic(a) -> int:
    from hamstersense.pose.synthetic import SyntheticAdapter, SyntheticSpec, write_synthetic_video

    out = Path(a.out)
    vid = write_synthetic_video(out / "synthetic_clip.mp4", SyntheticSpec(seed=a.seed))
    run_pipeline(vid, out / "run", SyntheticAdapter(), camera_view="top_down_fixed",
                 session_id="synthetic-demo", seed=a.seed)  # fmt: skip
    print(f"synthetic demo written to {out / 'run'} (NOT a measurement of any animal)")
    return EXIT_OK


def _cmd_sample(a) -> int:
    from hamstersense.io.video import VideoReader
    from hamstersense.report.exports import write_json
    from hamstersense.validation.sampling import declare_sample

    try:
        d = declare_sample(VideoReader(a.video), a.session_id, a.n, a.seed)
    except (VideoError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    write_json(Path(a.out), d)
    print(f"declared {len(d['frame_indices'])} model-independent frames for {d['session_id']} -> {a.out} "
          "(do this BEFORE running inference and keep the file)")
    return EXIT_OK


def _cmd_template(a) -> int:
    from hamstersense.validation.annotations import AnnotationError, read_review_index, write_template
    from hamstersense.validation.sampling import read_sample

    try:
        meta = json.loads(Path(a.metadata).read_text())
        sid, sha = meta["session_id"], meta["source"]["sha256"]
        if a.kind == "independent":
            if not a.sample:
                raise AnnotationError("--sample is required for kind=independent")
            smp = read_sample(a.sample)
            if smp["source_sha256"] != sha or smp["session_id"] != sid:
                raise AnnotationError("declared sample does not belong to the clip in --metadata")
            frames = smp["frame_indices"]
        else:
            if not a.review_index:
                raise AnnotationError("--review-index is required for kind=model_informed")
            frames = read_review_index(a.review_index)
        n = write_template(a.out, sid, sha, frames, a.split, a.kind)
    except (AnnotationError, ValueError, KeyError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    print(f"wrote {n} empty {a.kind} annotation rows to {a.out}")
    return EXIT_OK


def _cmd_evaluate(a) -> int:
    from hamstersense.validation.evaluate import evaluate, to_markdown
    from hamstersense.report.exports import write_json

    try:
        rep = evaluate(a.annotations, a.predictions, a.mapping, a.accept_threshold, a.within_norm, a.data_origin,
                       a.samples)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_INPUT
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "evaluation.json", rep)
    (out / "evaluation.md").write_text(to_markdown(rep))
    print(f"status: {rep['status']}  (see {out / 'evaluation.md'})")
    return EXIT_OK


def _cmd_check(a) -> int:
    from hamstersense.pose.dlc import check_upstream_api

    try:
        print(json.dumps(check_upstream_api(allow_untested_version=a.allow_untested_dlc_version)))
    except AdapterUnavailable as e:
        print(f"error: {e}", file=sys.stderr)
        return EXIT_ADAPTER
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="hamstersense", description="Pose-estimation research prototype (not a diagnostic tool).")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="process one clip locally (no upload)")
    r.add_argument("--video", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--adapter", choices=["synthetic", "dlc-superanimal-topviewmouse"], required=True)
    r.add_argument("--camera-view", choices=DECLARABLE_VIEWS, default="unknown")
    r.add_argument("--session-id")
    r.add_argument("--confidence-threshold", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD)
    r.add_argument("--review-frames", type=int, default=20)
    r.add_argument("--device", default="auto")
    r.add_argument("--allow-untested-dlc-version", action="store_true")
    r.add_argument("--weights-authorization", choices=list(AUTHORIZATION_BASES),
                   help="REQUIRED for the DeepLabCut adapter: your attestation of why you may use the restricted weights")
    r.add_argument("--independent-sample", help="declared sample JSON: excluded from review frames, hidden in annotated.mp4")
    r.add_argument("--reveal-independent-overlays", action="store_true",
                   help="draw keypoints on independent sample frames too (only after annotating them)")
    r.set_defaults(fn=_cmd_run)

    s = sub.add_parser("synthetic-demo", help="generate a synthetic clip and run the pipeline on it")
    s.add_argument("--out", required=True)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_synthetic)

    m = sub.add_parser("sample-frames", help="declare a model-independent evaluation sample (run BEFORE inference)")
    m.add_argument("--video", required=True)
    m.add_argument("--session-id", help="must match the session id used for the run (default: session-<hash12>)")
    m.add_argument("--n", type=int, default=20)
    m.add_argument("--seed", type=int, required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=_cmd_sample)

    t = sub.add_parser("annotation-template", help="empty annotation CSV bound to a clip by its source hash")
    t.add_argument("--metadata", required=True, help="metadata.json of the run (session id and source hash)")
    t.add_argument("--kind", choices=["independent", "model_informed"], default="independent")
    t.add_argument("--sample", help="declared sample JSON (kind=independent)")
    t.add_argument("--review-index", help="review_frames/index.csv (kind=model_informed difficult-frame review)")
    t.add_argument("--split", choices=["tuning", "heldout", ""], default="")
    t.add_argument("--out", required=True)
    t.set_defaults(fn=_cmd_template)

    e = sub.add_parser("evaluate", help="compare pose.csv with manual annotations (metadata.json must sit beside each pose.csv)")
    e.add_argument("--predictions", nargs="+", required=True)
    e.add_argument("--annotations", help="omit to get a NOT_EVALUATED report")
    e.add_argument("--samples", nargs="*", default=[], help="declared sample JSONs for the independent frames")
    e.add_argument("--mapping", required=True, help="built-in name (synthetic, dlc-topviewmouse) or a mapping JSON file")
    e.add_argument("--accept-threshold", type=float, help="confidence threshold chosen on tuning clips only")
    e.add_argument("--within-norm", type=float, default=0.10)
    e.add_argument("--data-origin", choices=["real", "synthetic", "unspecified"], default="unspecified")
    e.add_argument("--out", required=True)
    e.set_defaults(fn=_cmd_evaluate)

    c = sub.add_parser("check-upstream", help="verify installed deeplabcut against the tested API")
    c.add_argument("--allow-untested-dlc-version", action="store_true")
    c.set_defaults(fn=_cmd_check)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())

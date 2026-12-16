"""Helpers that back notebooks/01_pose_poc.ipynb so end users never write code, edit files or type shell commands.

Everything here is plain, testable Python. The notebook only collects form values, calls these functions and displays
results. No network access happens here except what the chosen adapter itself does (the real DeepLabCut adapter
downloads model weights on first use inside the user's Colab runtime; nothing is sent to an external inference API).
"""

from __future__ import annotations

import importlib.metadata as md
import json
import platform
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from hamstersense.io.video import VideoError, VideoReader
from hamstersense.media import InputVideoError, MediaError, find_ffmpeg, transcode_h264
from hamstersense.pose.dlc import AUTHORIZATION_BASES
from hamstersense.pose.protocol import AdapterUnavailable
from hamstersense.report.exports import write_json
from hamstersense.schema import DECLARABLE_VIEWS, SUPPORTED_VIEWS

NO_AUTHORIZATION = "none selected"
SESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
STAGES = ("preparing", "declaring_sample", "exporting_independent_frames", "loading_model", "inference", "quality", "writing", "playback")


class SettingsError(ValueError):
    """Raised with a plain-language message that tells the user which form field to change."""


class CpuNotConfirmed(SettingsError):
    """The real model was asked to run without a GPU and the person has not confirmed slow CPU inference. Nothing was started."""


@dataclass(frozen=True)
class Settings:
    camera_view: str = "unknown"
    session_id: str = "pilot-clip-01"
    sample_n: int = 20
    sample_seed: int = 12345
    confidence_threshold: float = 0.5  # pipeline acceptance threshold: written into exports
    view_threshold: float = 0.5  # dashboard display only
    weights_authorization: str = NO_AUTHORIZATION
    hosted_processing_ack: bool = False
    demo_mode: bool = False
    review_frames: int = 20
    report_include_review_frames: bool = False
    zip_include_original_video: bool = False


def validate_settings(s: Settings) -> list[str]:
    """Fail fast with actionable messages. Returns non-blocking warnings."""
    warn: list[str] = []
    if s.camera_view not in DECLARABLE_VIEWS:
        raise SettingsError(f"Camera view must be one of {', '.join(DECLARABLE_VIEWS)}.")
    if not SESSION_RE.match(s.session_id):
        raise SettingsError("Session ID: 1-64 characters, letters/digits/._- only, starting with a letter or digit. Do not use personal data.")
    if not 1 <= s.sample_n <= 500:
        raise SettingsError("Number of independent sample frames must be between 1 and 500.")
    for name in ("confidence_threshold", "view_threshold"):
        if not 0.0 <= getattr(s, name) <= 1.0:
            raise SettingsError(f"{name} must be between 0 and 1.")
    if not 0 <= s.review_frames <= 100:
        raise SettingsError("Number of model-informed review frames must be between 0 and 100.")
    if not s.demo_mode:
        if not s.hosted_processing_ack:
            raise SettingsError("Tick the box confirming that you understand your video is processed in Google's hosted Colab runtime (and that you may upload it).")
        if s.weights_authorization not in AUTHORIZATION_BASES:
            raise SettingsError("Choose how you are authorized to use the SuperAnimal-TopViewMouse weights (see the license note). "
                                "Private or hobby use is not assumed to be allowed; without a basis the real model will not run. "
                                "To only try the dashboard, tick 'demo mode'.")
    if s.camera_view not in SUPPORTED_VIEWS:
        warn.append(f"Camera view '{s.camera_view}' is not a supported view: keypoints are kept as raw values but marked not valid, "
                    "and no derived metrics are computed.")
    return warn


def in_colab() -> bool:
    return "google.colab" in sys.modules or Path("/content").exists() and "COLAB_RELEASE_TAG" in __import__("os").environ


def gpu_status() -> dict:
    """GPU availability for the start screen, WITHOUT importing PyTorch (so launching stays light and works before any engine is installed).

    Source order: PyTorch if it was already imported by something else in this process, else ``nvidia-smi``. ``engine.verify_gpu`` re-checks with PyTorch
    right before a real analysis. Never raises.
    """
    ok, name, err, source = False, None, None, "none"
    try:
        torch = sys.modules.get("torch")
        if torch is not None:
            ok = bool(torch.cuda.is_available())
            name = torch.cuda.get_device_name(0) if ok else None
            source = "torch"
        else:
            from hamstersense.runtime_info import _nvidia_smi

            smi = _nvidia_smi()
            ok, name, source = bool(smi), (smi or {}).get("name"), "nvidia-smi" if smi else "none"
    except Exception as e:  # noqa: BLE001 - report, do not crash the notebook
        ok, name, err = False, None, repr(e)
    guidance = ("GPU available." if ok else
                "No GPU detected. In Colab choose Runtime > Change runtime type > T4 GPU, then Runtime > Run all again. "
                "The model can run on CPU, but expect it to be much slower. Demo mode does not need a GPU.")
    return {"cuda_available": ok, "gpu": name, "torch_error": err, "guidance": guidance, "source": source}


def package_versions() -> dict:
    out = {}
    for p in ("hamstersense", "deeplabcut", "torch", "torchvision", "numpy", "opencv-python-headless", "pandas", "plotly", "ipywidgets"):
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def collect_provenance(s: Settings, repo_ref: str, commit: str, expected_commit: str, extra: dict | None = None) -> dict:
    p = {"repo_ref": repo_ref, "commit": commit, "expected_commit_enforced": bool(expected_commit), "python": sys.version.split()[0],
         "platform": platform.platform(), "packages": package_versions(), "gpu": gpu_status(), "ffmpeg": find_ffmpeg(),
         "runtime": {"in_colab": in_colab(), "hosted_processing_acknowledged": s.hosted_processing_ack},
         "settings": asdict(s),
         "weights_revision": "NOT exposed by the upstream API: record the Hugging Face file revision/date manually",
         "weights_authorization": {"declared_by_user": s.weights_authorization if not s.demo_mode else None, "verified": False}}  # fmt: skip
    if extra:
        p.update(extra)
    return p


def explain_error(e: BaseException) -> str:
    """Map an exception to plain language that says what to do next. The technical text is kept at the end."""
    t = f" (technical detail: {type(e).__name__}: {e})"
    if isinstance(e, SettingsError):
        return f"Setting problem: {e}"
    if isinstance(e, VideoError):
        return ("The video could not be used. Upload one upright .mp4 or .mov file without rotation metadata; re-export it from your phone or editor if needed." + t)
    if isinstance(e, AdapterUnavailable):
        return ("The pose model could not be started. Check that the setup cell finished without errors, that a GPU runtime is selected (or accept slow CPU), "
                "and that a weights-authorization basis is chosen. Nothing was analysed." + t)
    if isinstance(e, InputVideoError):
        return str(e)
    if isinstance(e, MediaError):
        return "The browser-playable copy of the video could not be made. The analysis files are still valid; playback is unavailable." + t
    if isinstance(e, MemoryError):
        return "The runtime ran out of memory. Use a shorter or lower-resolution clip, or switch to a higher-memory runtime." + t
    if isinstance(e, FileNotFoundError):
        return "An expected file is missing. Run the earlier cells (or Runtime > Run all) from the top, in order." + t
    if isinstance(e, ValueError):
        return "The inputs are inconsistent: " + str(e)
    return "Unexpected failure. No results were kept from this run." + t


def prepare_workspace(root: Path, session_id: str) -> Path:
    """Fresh per-session work directory: stale outputs of an earlier run are removed so they can never be shown as new."""
    work = Path(root) / "work" / session_id
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    return work


def _make_adapter(s: Settings, gpu: dict, allow_cpu: bool = False):
    """The real model only runs on the GPU unless the person explicitly confirmed CPU inference: there is no silent CPU fallback."""
    if s.demo_mode:
        from hamstersense.pose.synthetic import SyntheticAdapter

        return SyntheticAdapter()
    if not gpu["cuda_available"] and not allow_cpu:
        raise CpuNotConfirmed("No GPU is available and slow CPU analysis was not confirmed, so nothing was started. Choose a GPU runtime, or confirm that you accept slow CPU analysis.")
    from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse

    return DLCSuperAnimalTopViewMouse(device="cuda" if gpu["cuda_available"] else "cpu", weights_authorization=s.weights_authorization)


def model_identity(s: Settings, gpu: dict, adapter=None) -> dict:
    """Model id / adapter / revision as the pipeline will record them, WITHOUT loading weights (used to tell analyses apart before one starts)."""
    if adapter is None:
        if s.demo_mode:
            from hamstersense.pose.synthetic import SyntheticAdapter

            adapter = SyntheticAdapter()
        else:
            from hamstersense.pose.dlc import DLCSuperAnimalTopViewMouse

            adapter = DLCSuperAnimalTopViewMouse(device="cuda" if gpu.get("cuda_available") else "cpu", weights_authorization=s.weights_authorization)
    i = adapter.info()
    return {"model_id": i.model_id, "adapter": i.adapter, "revision": i.revision or "unrecorded", "is_scientific_inference": bool(i.is_scientific_inference),
            "device": (i.details or {}).get("device")}  # fmt: skip


class DeviceProbe:
    """Measures whether CUDA memory was actually used while inference ran (what really happened, not what was requested). Needs torch in-process."""

    def __init__(self, torch_module=None, allow_import: bool = True):
        self._torch = torch_module
        self.allow_import = allow_import
        self.available = False

    def _t(self):
        if self._torch is not None:
            return self._torch
        if not self.allow_import:
            return None
        try:
            import torch  # noqa: PLC0415

            return torch
        except Exception:  # noqa: BLE001
            return None

    def start(self) -> None:
        t = self._t()
        try:
            if t is not None and t.cuda.is_available():
                t.cuda.reset_peak_memory_stats()
            self.available = t is not None
        except Exception:  # noqa: BLE001
            self.available = False

    def stop(self) -> int | None:
        t = self._t()
        if t is None or not self.available:
            return None
        try:
            return int(t.cuda.max_memory_allocated()) if t.cuda.is_available() else 0
        except Exception:  # noqa: BLE001
            return None


def device_report(gpu: dict, scientific: bool, requested: str | None, peak_cuda_bytes: int | None, cpu_confirmed: bool) -> dict:
    """What the inference actually ran on. ``observed`` is 'gpu' only if CUDA memory use was measured; never inferred from availability alone."""
    rep = {"gpu_available_at_start": bool(gpu.get("cuda_available")), "gpu_name": gpu.get("gpu"), "requested": requested, "peak_cuda_bytes": peak_cuda_bytes,
           "cpu_confirmed_by_user": bool(cpu_confirmed and scientific)}  # fmt: skip
    if not scientific:
        rep.update(observed="not_applicable", basis="no pose model was used (synthetic stand-in or demo)")
    elif peak_cuda_bytes is None:
        rep.update(observed="unknown", basis="CUDA memory use could not be measured in this runtime (torch not available to the notebook process)")
    elif peak_cuda_bytes > 0:
        rep.update(observed="gpu", basis="CUDA memory was allocated by this process during inference")
    elif requested == "cpu":
        rep.update(observed="cpu", basis="CPU was requested and no CUDA memory was used")
    else:
        rep.update(observed="unknown", basis="the GPU was available but no CUDA memory use was observed during inference; the run may have used the CPU")
    return rep


def analyze(video: Path | None, work: Path, s: Settings, provenance: dict, progress: Callable[[str, float], None] | None = None,
            adapter=None, input_conversion: dict | None = None, allow_cpu: bool = False, device_probe: "DeviceProbe | None" = None) -> dict:  # fmt: skip
    """Full analysis for one clip. Order matters: the independent sample is declared and its raw frames exported BEFORE inference.

    `adapter` is for tests; normal use builds it from the settings. Returns paths and flags for the dashboard.
    """
    from hamstersense.annotate.frames import export_independent_frames
    from hamstersense.annotate.tool import build_annotation_tool
    from hamstersense.pipeline import run_pipeline
    from hamstersense.validation.sampling import declare_sample

    say = progress or (lambda stage, frac: None)
    warnings = validate_settings(s)
    work = Path(work)
    say("preparing", 0.0)
    if s.demo_mode:
        from hamstersense.pose.synthetic import SyntheticSpec, write_synthetic_video

        video = write_synthetic_video(work / "demo_clip.mp4", SyntheticSpec(seed=0))  # synthetic: not an animal
    if video is None or not Path(video).is_file():
        raise SettingsError("No video selected. Run the upload step and choose one .mp4 or .mov file (or tick demo mode).")
    video = Path(video)
    if video.suffix.lower() not in (".mp4", ".mov"):
        raise SettingsError("Only .mp4 and .mov files are supported.")

    reader = VideoReader(video)  # raises VideoError early
    say("declaring_sample", 0.02)
    sample = declare_sample(reader, s.session_id, min(s.sample_n, reader.info.frame_count_decoded), s.sample_seed)
    sample_path = work / "independent_sample.json"
    write_json(sample_path, sample)
    say("exporting_independent_frames", 0.04)
    frames_dir = work / "independent_frames"
    export_independent_frames(video, sample_path, frames_dir)
    tool_path = build_annotation_tool(frames_dir, work / "annotation_tool.html")

    gpu = provenance.get("gpu") or gpu_status()
    adapter = adapter or _make_adapter(s, gpu, allow_cpu)
    probe = device_probe or DeviceProbe(allow_import=bool(adapter.info().is_scientific_inference))  # a stand-in or demo run never loads PyTorch
    run_dir = work / "run"
    shutil.rmtree(run_dir, ignore_errors=True)
    t0 = time.time()

    def prog(stage: str, frac: float) -> None:
        say(stage, 0.06 + 0.84 * max(0.0, min(1.0, frac)))

    probe.start()
    meta = run_pipeline(video, run_dir, adapter, camera_view=s.camera_view, session_id=s.session_id,
                        confidence_threshold=s.confidence_threshold, review_frames_n=s.review_frames,
                        independent_sample=sample_path, progress=prog)  # fmt: skip
    peak = probe.stop()
    for f in ("pose.csv", "metadata.json", "quality_summary.json", "quality_frames.csv", "annotated.mp4"):
        if not (run_dir / f).is_file() or (run_dir / f).stat().st_mtime < t0 - 1:
            raise FileNotFoundError(f"{f} is missing or stale after the run")
    provenance = dict(provenance)
    ai = adapter.info()
    provenance["device"] = device_report(gpu, bool(ai.is_scientific_inference), (ai.details or {}).get("device"), peak, allow_cpu and not gpu.get("cuda_available"))
    if input_conversion is not None:  # coordinate provenance: analysis frame <-> the user's original file
        conv = {k: (str(v) if isinstance(v, Path) else v) for k, v in input_conversion.items()}
        provenance["input_conversion"] = conv
        write_json(run_dir / "input_conversion.json", conv)
    write_json(run_dir / "provenance_notebook.json", provenance)

    say("playback", 0.92)
    play = work / "playback"
    play.mkdir(exist_ok=True)
    orig_play = ann_play = None
    try:
        orig_play = transcode_h264(video, play / "original_h264.mp4")
        ann_play = transcode_h264(run_dir / "annotated.mp4", play / "annotated_h264.mp4")
    except MediaError as e:
        warnings.append(explain_error(e))
    say("playback", 1.0)
    return {"video": video, "run_dir": run_dir, "work": work, "sample_path": sample_path, "frames_dir": frames_dir,
            "annotation_tool": tool_path, "original_playback": orig_play, "annotated_playback": ann_play,
            "warnings": warnings, "metadata": meta, "device": provenance["device"]}  # fmt: skip


def make_report(run_dir: Path, work: Path, s: Settings, evaluation_path: Path | None = None) -> Path:
    from hamstersense.dashboard.data import load_run
    from hamstersense.dashboard.report import build_report

    run = load_run(run_dir, evaluation_path)
    return build_report(run, Path(work) / f"hamstersense_report_{s.session_id}.html", s.view_threshold, s.report_include_review_frames)


def make_bundle(run_dir: Path, work: Path, s: Settings, evaluation_path: Path | None = None, video: Path | None = None,
                report: Path | None = None, out_zip: Path | None = None) -> Path:  # fmt: skip
    """ZIP of analysis artifacts (+ report if given, independent frames + tool). Original video only if the settings say so."""
    from hamstersense.dashboard.bundle import build_bundle
    from hamstersense.dashboard.data import load_run

    run = load_run(run_dir, evaluation_path)
    extra = {}
    tool = Path(work) / "annotation_tool.html"
    if tool.is_file():
        extra["independent_frames/annotation_tool.html"] = tool
    if evaluation_path and Path(evaluation_path).is_file():
        extra["analysis_evaluation/evaluation.json"] = Path(evaluation_path)
    return build_bundle(run, out_zip or Path(work) / f"hamstersense_{s.session_id}.zip", [report] if report else [], Path(work) / "independent_frames",
                        Path(work) / "independent_sample.json", extra, video if s.zip_include_original_video else None)  # fmt: skip


def make_minimal_bundle(run_dir: Path, work: Path, out_zip: Path, extra_note: str = "") -> Path:
    """Last-resort ZIP that needs nothing but the files on disk: no dashboard data layer, no plotting. Every file is hashed in MANIFEST.json.

    Used when the normal bundle cannot be built, so that completed inference output is never lost to a bug in the presentation layer.
    """
    import hashlib
    import zipfile

    work, run_dir = Path(work), Path(run_dir)
    entries: dict[str, Path] = {}
    for p in sorted(run_dir.rglob("*")):
        if p.is_file():
            entries[f"analysis/{p.relative_to(run_dir).as_posix()}"] = p
    for name in ("independent_sample.json", "annotation_tool.html"):
        if (work / name).is_file():
            entries[f"independent_frames/{name}"] = work / name
    if (work / "independent_frames").is_dir():
        for p in sorted((work / "independent_frames").rglob("*")):
            if p.is_file():
                entries[f"independent_frames/{p.relative_to(work / 'independent_frames').as_posix()}"] = p
    manifest = {"kind": "hamstersense_bundle_minimal", "note": "built without the dashboard layer because the normal bundle could not be built. " + extra_note,
                "original_video_included": False, "scientific_validation_claimed": False,
                "files": {k: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size} for k, p in entries.items()}}  # fmt: skip
    out_zip = Path(out_zip)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README.txt", "HamsterSense analysis files (minimal bundle). Research prototype; not a diagnostic tool. See MANIFEST.json.\n")
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True))
        for k, p in entries.items():
            z.write(p, k)
    return out_zip


def persist_results(run_dir: Path, work: Path, s: Settings, out_dir: Path, video: Path | None = None) -> dict:
    """Write a durable ZIP of a finished analysis right after inference, before any dashboard/report is attempted.

    The ZIP lives in ``out_dir`` (outside the per-session work folder, so a later analysis cannot wipe it). It needs neither plotting nor a report.
    Falls back to the minimal bundle if the normal one cannot be built. Raises only if even the minimal ZIP fails.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    target = out_dir / f"hamstersense_{s.session_id}_{stamp}.zip"
    n = 1
    while target.exists():  # an earlier ZIP is never overwritten, not even by a second analysis in the same second
        n += 1
        target = out_dir / f"hamstersense_{s.session_id}_{stamp}-{n}.zip"
    try:
        zip_path, kind, note = make_bundle(run_dir, work, s, None, video, None, out_zip=target), "full", None
    except Exception as e:  # noqa: BLE001 - presentation-adjacent failure must not lose the data
        zip_path, kind, note = make_minimal_bundle(run_dir, work, target, f"normal bundle failed: {type(e).__name__}: {e}"), "minimal", f"{type(e).__name__}: {e}"
    return {"zip": zip_path, "kind": kind, "note": note, "bytes": Path(zip_path).stat().st_size}


def export_all(run_dir: Path, work: Path, s: Settings, evaluation_path: Path | None = None, video: Path | None = None) -> dict:
    """HTML report + ZIP bundle (original video only if the user ticked the box)."""
    report = make_report(run_dir, work, s, evaluation_path)
    return {"report": report, "bundle": make_bundle(run_dir, work, s, evaluation_path, video, report)}


def evaluate_uploaded(annotations: Path, mapping_json: Path, run_dir: Path, sample_path: Path, accept_threshold: float, out_dir: Path) -> dict:
    """Run the existing evaluator on user-provided real annotations. Never confirms a landmark mapping itself.

    The mapping JSON must already carry the human sign-off; the evaluator rejects it otherwise.
    """
    from hamstersense.validation.evaluate import evaluate, to_markdown

    rep = evaluate(annotations, [Path(run_dir) / "pose.csv"], str(mapping_json), accept_threshold, data_origin="real", sample_paths=[sample_path])
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "evaluation.json", rep)
    (out_dir / "evaluation.md").write_text(to_markdown(rep))
    return rep


def demo_note() -> str:
    return json.dumps({"demo_mode": "synthetic video and synthetic adapter: a software check, NOT a measurement of any animal or model"})

"""DeepLabCut SuperAnimal-TopViewMouse zero-shot adapter (FR-03).

Verified against the source of deeplabcut==3.0.3 (PyPI wheel), 2026-12-15:

    deeplabcut.video_inference_superanimal(
        videos, superanimal_name, model_name, detector_name=None, scale_list=None,
        video_extensions=None, dest_folder=None, cropping=None, video_adapt=False, ...,
        pcutoff=0.1, ..., max_individuals=10, ..., device="auto", ..., create_labeled_video=True)

* ``hrnet_w32`` is a top-down PyTorch model and REQUIRES ``detector_name``
  (documented value: ``fasterrcnn_resnet50_fpn_v2``).
* Returns ``{video_path: DataFrame}``; columns are a MultiIndex
  (scorer, individuals, bodyparts, coords) with coords x, y, likelihood. The same frame data is
  written to ``<dest_folder>/<video_stem>_<scorer>.h5``.
* If the detector finds nothing in the whole video the call raises ``RuntimeError``.
* Weights are downloaded from Hugging Face at first use (network required, NOT in CI).

This module has not been executed against the real model in the development sandbox
(Hugging Face access unavailable). Confidence is the raw model likelihood.
"""

from __future__ import annotations

import importlib
import contextlib
import inspect
import io
import logging
import math
import tempfile
import warnings
from pathlib import Path
from typing import Any

from hamstersense.io.video import VideoReader
from hamstersense.pose.protocol import AdapterUnavailable, FramePrediction, ModelInfo, RawKeypoint

TESTED_DLC_VERSION = "3.0.3"
SUPERANIMAL_NAME = "superanimal_topviewmouse"
MODEL_NAME = "hrnet_w32"
DETECTOR_NAME = "fasterrcnn_resnet50_fpn_v2"
REQUIRED_PARAMS = (
    "videos",
    "superanimal_name",
    "model_name",
    "detector_name",
    "dest_folder",
    "max_individuals",
    "create_labeled_video",
    "device",
)
# Native keypoints of superanimal_topviewmouse per deeplabcut/modelzoo/project_configs (3.0.3).
NATIVE_LANDMARKS = (
    "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip", "left_eye", "right_eye",
    "neck", "mid_back", "mouse_center", "mid_backend", "mid_backend2", "mid_backend3",
    "tail_base", "tail1", "tail2", "tail3", "tail4", "tail5", "left_shoulder", "left_midside",
    "left_hip", "right_shoulder", "right_midside", "right_hip", "tail_end", "head_midpoint",
)  # fmt: skip

AUTHORIZATION_BASES = ("academic-noncommercial", "licensor-written-permission")
MODEL_CARD_URL = "https://huggingface.co/mwmathis/DeepLabCutModelZoo-SuperAnimal-TopViewMouse"
LICENSE_NOTE = (
    "Model weights are NOT covered by the HamsterSense Apache-2.0 code license. SuperAnimal-TopViewMouse weights: "
    f"'Modified MIT' per the model card ({MODEL_CARD_URL}): academic, non-commercial use only; must not be used to "
    "deliberately harm animals; the card does not say whether private/hobby use qualifies, so check with the licensors "
    "before relying on it. deeplabcut itself: LGPL-3.0-or-later. Weights are downloaded by the user at run time and "
    "never redistributed here."
)


def check_upstream_api(module: Any = None, allow_untested_version: bool = False) -> dict:
    """Check the *installed* deeplabcut against what this adapter was written for.

    Raises AdapterUnavailable if not installed, the entry point or required parameters are
    missing, or the version differs from the tested pin (unless explicitly allowed).
    """
    if module is None:
        try:
            module = importlib.import_module("deeplabcut")
        except Exception as e:  # ImportError or heavy-dependency failures
            raise AdapterUnavailable(
                f"deeplabcut could not be imported ({type(e).__name__}: {e}); "
                f"install the optional extra: pip install 'hamstersense[dlc]' (tested: deeplabcut=={TESTED_DLC_VERSION})"
            ) from e
    version = getattr(module, "__version__", None)
    fn = getattr(module, "video_inference_superanimal", None)
    if fn is None:
        raise AdapterUnavailable("deeplabcut.video_inference_superanimal not found in the installed version")
    params = set(inspect.signature(fn).parameters)
    missing = [p for p in REQUIRED_PARAMS if p not in params]
    if missing:
        raise AdapterUnavailable(f"installed deeplabcut lacks required parameters: {missing}")
    matches = version == TESTED_DLC_VERSION
    if not matches and not allow_untested_version:
        raise AdapterUnavailable(
            f"installed deeplabcut {version} differs from the tested version {TESTED_DLC_VERSION}; "
            "re-verify the API and pass allow_untested_version=True to proceed at your own risk"
        )
    return {"deeplabcut_version": version, "tested_version": TESTED_DLC_VERSION, "matches_tested": matches,
            "signature_ok": True,
            "check_kind": "signature_inspection_only",
            "runtime_tested": False}  # inference itself has NOT been exercised by this check  # fmt: skip


class _capture:
    """Collect what the upstream library writes to stdout/stderr (tqdm bars included), the ``logging`` module and ``warnings`` while it runs,
    so the main views stay readable and the text is available in Technical details. Output written by C extensions straight to the OS file
    descriptors cannot be captured this way; that limit is recorded in the result."""

    def __enter__(self):
        self._out, self._err = io.StringIO(), io.StringIO()
        self._records: list[str] = []
        outer = self

        class _H(logging.Handler):
            def emit(self, record):  # noqa: D401
                outer._records.append(f"{record.levelname} {record.name}: {record.getMessage()}")

        self._handler = _H(level=logging.DEBUG)
        self._root = logging.getLogger()
        self._old_level = self._root.level
        self._root.addHandler(self._handler)
        if self._root.level > logging.INFO or self._root.level == logging.NOTSET:
            self._root.setLevel(logging.INFO)
        self._stack = contextlib.ExitStack()
        self._stack.enter_context(contextlib.redirect_stdout(self._out))
        self._stack.enter_context(contextlib.redirect_stderr(self._err))
        self._w = self._stack.enter_context(warnings.catch_warnings(record=True))
        warnings.simplefilter("always")
        return self

    def __exit__(self, *exc):
        self._stack.close()
        self._root.removeHandler(self._handler)
        self._root.setLevel(self._old_level)
        return False

    def result(self, max_chars: int) -> dict:
        warn_lines = [f"WARNING {w.category.__name__}: {w.message} ({w.filename}:{w.lineno})" for w in self._w]
        parts = []
        for title, body in (("stdout", self._out.getvalue()), ("stderr", self._err.getvalue()), ("logging", "\n".join(self._records)), ("warnings", "\n".join(warn_lines))):
            body = body.replace("\r", "\n")
            if body.strip():
                parts.append(f"===== {title} =====\n{body.rstrip()}\n")
        text = "\n".join(parts)
        truncated = len(text) > max_chars
        if truncated:
            half = max_chars // 2
            text = text[:half] + f"\n\n... [{len(text) - max_chars} characters omitted] ...\n\n" + text[-half:]
        return {"log_text": text or "(DeepLabCut wrote nothing to stdout, stderr, logging or warnings that could be captured)", "truncated": truncated,
                "n_warnings": len(warn_lines), "note": "captured from Python streams, logging and warnings; output written directly to OS file descriptors is not captured"}  # fmt: skip


def _finite(v: Any) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def parse_superanimal_dataframe(df: Any, n_frames: int) -> list[FramePrediction]:
    """Convert the DataFrame returned by video_inference_superanimal into FramePredictions.

    Handles NaN and (unverified assumption) negative-likelihood sentinels as missing. Raises on
    more than one individual because max_individuals=1 is requested (single-animal scope).
    """
    cols = df.columns
    names = list(cols.names)
    if names != ["scorer", "individuals", "bodyparts", "coords"]:
        raise AdapterUnavailable(f"unexpected result column levels {names}; upstream format changed?")
    individuals = list(dict.fromkeys(cols.get_level_values("individuals")))
    if len(individuals) != 1:
        raise AdapterUnavailable(f"expected exactly one individual, got {individuals}")
    ind = individuals[0]
    bodyparts = list(dict.fromkeys(cols.get_level_values("bodyparts")))
    scorer = cols.get_level_values("scorer")[0]
    out: list[FramePrediction] = []
    for pos, idx in enumerate(df.index):
        i = int(idx)
        if i >= n_frames:
            break
        row = df.iloc[pos]
        kps: dict[str, RawKeypoint] = {}
        any_pt = False
        for bp in bodyparts:
            x, y, c = (row[(scorer, ind, bp, k)] for k in ("x", "y", "likelihood"))
            if _finite(x) and _finite(y) and _finite(c) and float(c) >= 0:
                kps[bp] = RawKeypoint(float(x), float(y), float(c))
                any_pt = True
            else:
                kps[bp] = RawKeypoint(None, None, None)
        out.append(FramePrediction(i, any_pt, kps))
    return out


class DLCSuperAnimalTopViewMouse:
    def __init__(self, device: str = "auto", allow_untested_version: bool = False, work_dir: str | Path | None = None,
                 weights_authorization: str | None = None):  # fmt: skip
        """``weights_authorization`` is the USER's attestation of why they may use the restricted weights
        (one of AUTHORIZATION_BASES). It is recorded, not verified; without it real inference is refused.
        Private or hobby use is not assumed to be authorized by the model license."""
        self.weights_authorization = weights_authorization
        self.device = device
        self.allow_untested_version = allow_untested_version
        self.work_dir = Path(work_dir) if work_dir else None
        self._api: dict | None = None
        self._diag: dict | None = None

    MAX_LOG_CHARS = 400_000

    def captured_output(self) -> dict | None:
        """Everything DeepLabCut printed, logged or warned during the last ``predict`` (None before the first call)."""
        return self._diag

    def info(self) -> ModelInfo:
        return ModelInfo(
            model_id=f"{SUPERANIMAL_NAME}_{MODEL_NAME}+{DETECTOR_NAME}",
            adapter="hamstersense.pose.dlc.DLCSuperAnimalTopViewMouse",
            native_landmarks=NATIVE_LANDMARKS,
            revision=None,  # Hugging Face file revision is not exposed by the upstream API; record manually
            license_note=LICENSE_NOTE,
            is_scientific_inference=True,
            details={
                "zero_shot": True,
                "video_adapt": False,
                "max_individuals": 1,
                "device": self.device,
                "weights_authorization": {"declared_by_user": self.weights_authorization, "verified": False,
                                          "model_card": MODEL_CARD_URL},  # fmt: skip
                "upstream_api": self._api,
                "note": "mouse-trained model; transfer to hamsters unvalidated",
            },
        )

    def predict(self, video: VideoReader):
        if self.weights_authorization not in AUTHORIZATION_BASES:
            raise AdapterUnavailable(
                "real inference needs an explicit weights-license authorization "
                f"(one of {', '.join(AUTHORIZATION_BASES)}). The SuperAnimal-TopViewMouse weights are licensed for academic, "
                "non-commercial use only and private/hobby use is not assumed to qualify; obtain permission from the "
                f"licensors if unsure ({MODEL_CARD_URL})."
            )
        self._api = check_upstream_api(allow_untested_version=self.allow_untested_version)
        if video.info.orientation_meta_deg not in (None, 0):
            # We cannot verify that DeepLabCut's decoder applies the same rotation as ours.
            raise AdapterUnavailable(
                f"video has rotation metadata ({video.info.orientation_meta_deg} deg); coordinate frame agreement "
                "with the upstream decoder is unverified. Re-encode upright before running this adapter."
            )
        import deeplabcut  # noqa: PLC0415 (optional heavy dependency)

        with tempfile.TemporaryDirectory(dir=self.work_dir) as tmp, _capture() as cap:
            try:
                results = deeplabcut.video_inference_superanimal(
                    [str(video.path)],
                    SUPERANIMAL_NAME,
                    MODEL_NAME,
                    detector_name=DETECTOR_NAME,
                    dest_folder=tmp,
                    max_individuals=1,
                    video_adapt=False,
                    create_labeled_video=False,
                    device=self.device,
                )
            except RuntimeError as e:
                # Upstream raises RuntimeError when no individual is detected anywhere in the video.
                if "No pose predictions" in str(e):
                    self._diag = cap.result(self.MAX_LOG_CHARS)
                    return [FramePrediction(i, False, {}) for i in range(video.info.frame_count_decoded)]
                self._diag = cap.result(self.MAX_LOG_CHARS)
                raise
        self._diag = cap.result(self.MAX_LOG_CHARS)
        df = results[str(video.path)]
        return parse_superanimal_dataframe(df, video.info.frame_count_decoded)

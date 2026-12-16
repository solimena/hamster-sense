"""Grounding DINO open-vocabulary detector via transformers. NOT RUN in the development sandbox; follows the model card (AutoProcessor,
AutoModelForZeroShotObjectDetection, post_process_grounded_object_detection; prompt lower-cased and ending with a full stop)."""
from __future__ import annotations

import importlib.util

import numpy as np

from ..types import Detection
from .base import BackendInfo, BackendUnavailable

MODEL_ID = "IDEA-Research/grounding-dino-base"
LICENSE = "model card: Apache-2.0"


class GroundingDinoDetector:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None, box_threshold: float = 0.25, text_threshold: float = 0.25):
        self.model_id, self.device, self.box_threshold, self.text_threshold = model_id, device, box_threshold, text_threshold
        self._m = self._p = None
        self._rev = None

    def info(self) -> BackendInfo:
        return BackendInfo("grounding_dino", "detector", self.model_id, self._rev, LICENSE,
                           details={"box_threshold": self.box_threshold, "text_threshold": self.text_threshold, "tested": False})

    def _load(self):
        if self._m is not None:
            return
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
            raise BackendUnavailable("Grounding DINO needs the 'transformers' and 'torch' packages (install the tracking extra).")
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
        try:
            self._p = AutoProcessor.from_pretrained(self.model_id)
            self._m = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id)
        except Exception as ex:  # noqa: BLE001
            raise BackendUnavailable(f"Grounding DINO weights could not be loaded: {type(ex).__name__}: {ex}") from ex
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._m.to(self.device).eval()
        self._rev = getattr(getattr(self._m, "config", None), "_commit_hash", None)

    def detect(self, image_bgr: np.ndarray, queries: tuple[str, ...]) -> list[Detection]:
        self._load()
        import torch
        from PIL import Image
        rgb = Image.fromarray(image_bgr[:, :, ::-1])
        text = " ".join(q.lower().rstrip(".") + "." for q in queries)
        inputs = self._p(images=rgb, text=text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._m(**inputs)
        kw = dict(target_sizes=[rgb.size[::-1]])
        try:
            res = self._p.post_process_grounded_object_detection(out, inputs.input_ids, box_threshold=self.box_threshold, text_threshold=self.text_threshold, **kw)[0]
        except TypeError:  # newer transformers renamed the threshold arguments
            res = self._p.post_process_grounded_object_detection(out, inputs.input_ids, threshold=self.box_threshold, text_threshold=self.text_threshold, **kw)[0]
        labels = res.get("text_labels", res.get("labels", []))
        return sorted((Detection(tuple(float(v) for v in b), float(s), str(l)) for b, s, l in zip(res["boxes"].tolist(), res["scores"].tolist(), labels)),
                      key=lambda d: -d.score)

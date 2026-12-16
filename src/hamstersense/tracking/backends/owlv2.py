"""OWLv2 open-vocabulary detector via Hugging Face transformers. NOT RUN in the development sandbox (Hugging Face is unreachable there): the call
pattern follows the model card (Owlv2Processor, Owlv2ForObjectDetection, post_process_object_detection) and must be verified on a real runtime."""
from __future__ import annotations

import importlib.util

import numpy as np

from ..types import Detection
from .base import BackendInfo, BackendUnavailable

MODEL_ID = "google/owlv2-base-patch16-ensemble"
LICENSE = "model card: Apache-2.0"


class Owlv2Detector:
    def __init__(self, model_id: str = MODEL_ID, device: str | None = None, threshold: float = 0.1):
        self.model_id, self.device, self.threshold = model_id, device, threshold
        self._m = self._p = None
        self._rev = None

    def info(self) -> BackendInfo:
        return BackendInfo("owlv2", "detector", self.model_id, self._rev, LICENSE, details={"threshold": self.threshold, "tested": False})

    def _load(self):
        if self._m is not None:
            return
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
            raise BackendUnavailable("OWLv2 needs the 'transformers' and 'torch' packages (install the tracking extra).")
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        try:
            self._p = Owlv2Processor.from_pretrained(self.model_id)
            self._m = Owlv2ForObjectDetection.from_pretrained(self.model_id)
        except Exception as ex:  # noqa: BLE001 - offline, blocked host, gated or missing weights
            raise BackendUnavailable(f"OWLv2 weights could not be loaded: {type(ex).__name__}: {ex}") from ex
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._m.to(self.device).eval()
        self._rev = getattr(getattr(self._m, "config", None), "_commit_hash", None)

    def detect(self, image_bgr: np.ndarray, queries: tuple[str, ...]) -> list[Detection]:
        self._load()
        import torch
        from PIL import Image
        rgb = Image.fromarray(image_bgr[:, :, ::-1])
        inputs = self._p(text=[list(queries)], images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            out = self._m(**inputs)
        # OWLv2 pads the image to a square: boxes are relative to the padded square, so the target size is (max side, max side).
        side = max(rgb.size)
        res = self._p.post_process_object_detection(out, threshold=self.threshold, target_sizes=torch.tensor([[side, side]]))[0]
        dets = []
        for b, s, l in zip(res["boxes"].tolist(), res["scores"].tolist(), res["labels"].tolist()):
            x0, y0, x1, y1 = (max(0.0, b[0]), max(0.0, b[1]), min(float(rgb.size[0]), b[2]), min(float(rgb.size[1]), b[3]))
            if x1 > x0 and y1 > y0:
                dets.append(Detection((x0, y0, x1, y1), float(s), queries[int(l)] if int(l) < len(queries) else ""))
        return sorted(dets, key=lambda d: -d.score)

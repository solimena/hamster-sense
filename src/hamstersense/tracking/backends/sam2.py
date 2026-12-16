"""SAM 2.1 video segmentation/tracking (facebook/sam2, Apache-2.0 code and checkpoints; needs Python >= 3.10 and torch >= 2.5.1 per the project page).

NOT RUN in the development sandbox. The call pattern (build/from_pretrained video predictor, init_state, add_new_points_or_box, propagate_in_video) follows
the project README and must be verified on a real runtime. SAM 2 receives a *processing copy* of the frames (JPEG, longest side <= ``max_side``);
masks are mapped back to the ORIGINAL frame size, and the transform is recorded in ``BackendInfo.processing_transform``. The original frames are untouched.
"""
from __future__ import annotations

import importlib.util
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

from ..types import Observation, Prompt
from .base import BackendInfo, BackendUnavailable

SIZES = {"tiny": "facebook/sam2.1-hiera-tiny", "small": "facebook/sam2.1-hiera-small", "base_plus": "facebook/sam2.1-hiera-base-plus",
         "large": "facebook/sam2.1-hiera-large"}
LICENSE = "SAM 2.1 code and checkpoints: Apache-2.0 (project README)"


class Sam2Tracker:
    def __init__(self, size: str = "tiny", device: str | None = None, max_side: int = 640, offload_to_cpu: bool = True):
        if size not in SIZES:
            raise ValueError(f"size must be one of {sorted(SIZES)}")
        self.size, self.device, self.max_side, self.offload = size, device, max_side, offload_to_cpu
        self._pred = None
        self._scale = 1.0

    def info(self) -> BackendInfo:
        return BackendInfo(f"sam2.1_{self.size}", "tracker", SIZES[self.size], None, LICENSE,
                           processing_transform=f"processing copy: JPEG q95, longest side <= {self.max_side}px (scale {self._scale:.4f}); masks resized back to original frame size",
                           details={"offload_to_cpu": self.offload, "tested": False, "needs": "python>=3.10, torch>=2.5.1"})

    def _load(self):
        if self._pred is not None:
            return
        if importlib.util.find_spec("sam2") is None or importlib.util.find_spec("torch") is None:
            raise BackendUnavailable("SAM 2.1 needs the 'sam2' and 'torch' packages (pip install of facebookresearch/sam2).")
        import torch
        from sam2.sam2_video_predictor import SAM2VideoPredictor
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        try:
            self._pred = SAM2VideoPredictor.from_pretrained(SIZES[self.size], device=self.device)
        except Exception as ex:  # noqa: BLE001
            raise BackendUnavailable(f"SAM 2.1 weights could not be loaded: {type(ex).__name__}: {ex}") from ex

    def track(self, video, prompt: Prompt, end_frame: int):
        self._load()
        import torch
        h, w = video.info.height, video.info.width
        self._scale = min(1.0, self.max_side / max(h, w))
        tmp = Path(tempfile.mkdtemp(prefix="hs-sam2-"))
        try:
            kept: list[int] = []
            for fr in video.frames():
                if fr.index < prompt.frame_index:
                    continue
                if fr.index >= end_frame:
                    break
                img = fr.image if self._scale == 1.0 else cv2.resize(fr.image, (round(w * self._scale), round(h * self._scale)), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(tmp / f"{len(kept):06d}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                kept.append(fr.index)
            if not kept:
                return
            kw = {"offload_video_to_cpu": True, "offload_state_to_cpu": True} if self.offload else {}
            amp = torch.autocast("cuda", dtype=torch.bfloat16) if self.device == "cuda" else torch.autocast("cpu", enabled=False)
            with torch.inference_mode(), amp:
                state = self._pred.init_state(video_path=str(tmp), **kw)
                s = self._scale
                box = None if prompt.box is None else np.array([v * s for v in prompt.box], dtype=np.float32)
                pts = None if prompt.point is None else np.array([[prompt.point[0] * s, prompt.point[1] * s]], dtype=np.float32)
                self._pred.add_new_points_or_box(state, frame_idx=0, obj_id=1, points=pts, labels=None if pts is None else np.array([1], np.int32), box=box)
                seen = set()
                for k, _ids, logits in self._pred.propagate_in_video(state):
                    m = (logits[0, 0] > 0.0).cpu().numpy()
                    if self._scale != 1.0:
                        m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
                    seen.add(k)
                    yield Observation(kept[k], m if m.any() else None, None, None)  # SAM 2 gives no per-frame score here: none is invented
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

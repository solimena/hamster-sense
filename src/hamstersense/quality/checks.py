"""Per-frame quality flags (FR-02, partial).

Implemented: blur (variance of Laplacian) and luminance. Thresholds are experimental,
uncalibrated engineering defaults and must be reviewed per setup.
Everything else is reported as ``unknown`` rather than a fabricated pass.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from hamstersense.schema import (
    Q_FLAGGED,
    Q_OK,
    Q_UNKNOWN,
    Q_UNSUPPORTED,
    SUPPORTED_VIEWS,
)


@dataclass(frozen=True)
class QualityConfig:
    blur_min_laplacian_var: float = 30.0  # experimental, uncalibrated
    luminance_min: float = 40.0  # experimental, uncalibrated (0-255)
    luminance_max: float = 220.0  # experimental, uncalibrated

    def to_dict(self) -> dict:
        return {**self.__dict__, "status": "experimental_uncalibrated"}


def assess_frame(image: np.ndarray, camera_view: str, cfg: QualityConfig) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    lum = float(gray.mean())
    if camera_view in SUPPORTED_VIEWS:
        view = "declared_supported"  # user declaration; pixels are not checked
    elif camera_view == "unknown":
        view = Q_UNKNOWN
    else:
        view = Q_UNSUPPORTED
    return {
        "blur_laplacian_var": round(lap, 3),
        "blur": Q_FLAGGED if lap < cfg.blur_min_laplacian_var else Q_OK,
        "mean_luminance": round(lum, 3),
        "light": Q_FLAGGED if (lum < cfg.luminance_min or lum > cfg.luminance_max) else Q_OK,
        "camera_movement": Q_UNKNOWN,  # not implemented in v0.1
        "occlusion": Q_UNKNOWN,  # not implemented in v0.1
        "out_of_frame": Q_UNKNOWN,  # not implemented in v0.1
        "view": view,  # declared by the user, not inferred from pixels
    }

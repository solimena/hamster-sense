"""Automatic zoom on the animal for the representative photograph. Pure geometry + OpenCV; no model."""
from __future__ import annotations

import numpy as np

MIN_CONFIDENCE_FOR_CROP = 0.3  # only to frame the picture; the crop is cosmetic and says nothing about health or accuracy


def crop_box(width: int, height: int, points: list[tuple[float, float]], margin: float = 0.45, min_frac: float = 0.25,
             aspect: float = 4 / 3) -> tuple[int, int, int, int] | None:
    """Square-ish crop (x0, y0, x1, y1) around the points with a margin, at least ``min_frac`` of the frame, inside the frame. None = no points."""
    if not points:
        return None
    xs, ys = [p[0] for p in points], [p[1] for p in points]
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    w, h = (max(xs) - min(xs)) * (1 + 2 * margin), (max(ys) - min(ys)) * (1 + 2 * margin)
    w, h = max(w, h * aspect), max(h, w / aspect)
    w, h = max(w, width * min_frac), max(h, height * min_frac)
    w, h = min(w, width), min(h, height)
    x0 = int(round(min(max(cx - w / 2, 0), width - w)))
    y0 = int(round(min(max(cy - h / 2, 0), height - h)))
    return x0, y0, int(round(x0 + w)), int(round(y0 + h))


def zoom_to_animal(img: np.ndarray, rows: list[dict], exclude_prefix: str = "tail") -> tuple[np.ndarray, dict]:
    """Crop the CLEAN frame to the animal. Tail landmarks are ignored for framing (a long tail would shrink the zoom). Returns (image, info)."""
    h, w = img.shape[:2]
    pts = [(r["x_px"], r["y_px"]) for r in rows if r.get("x_px") is not None and r.get("confidence") is not None
           and r["confidence"] >= MIN_CONFIDENCE_FOR_CROP and not str(r["landmark"]).startswith(exclude_prefix)]
    box = crop_box(w, h, pts)
    if box is None:
        return img, {"zoomed": False, "reason": "no_points", "box": None}
    x0, y0, x1, y1 = box
    if (x1 - x0) * (y1 - y0) >= 0.95 * w * h:
        return img, {"zoomed": False, "reason": "already_framed", "box": box}
    return img[y0:y1, x0:x1].copy(), {"zoomed": True, "reason": "ok", "box": box, "scale": round(w / max(1, x1 - x0), 2)}

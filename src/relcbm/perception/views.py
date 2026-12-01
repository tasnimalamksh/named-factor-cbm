"""View construction: person/object crops and the person-and-object-removed scene view."""
from __future__ import annotations

import cv2
import numpy as np


def remove_regions(img: np.ndarray, mask: np.ndarray, mode: str = "inpaint", dilate_px: int = 7,
                   max_side: int = 512) -> np.ndarray:
    """Erase `mask` from `img` (H,W,3 uint8) by Telea inpainting (or grey fill)."""
    if mask is None or not mask.any():
        return img.copy()
    m = mask.astype(np.uint8)
    if dilate_px > 0:
        m = cv2.dilate(m, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
    if mode == "grey":
        out = img.copy()
        out[m > 0] = 128
        return out
    H, W = img.shape[:2]
    s = min(1.0, max_side / max(H, W))
    small = cv2.resize(img, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
    ms = cv2.resize(m, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_NEAREST) if s < 1 else m
    filled = cv2.inpaint(small, ms * 255, 5, cv2.INPAINT_TELEA)
    if s < 1:
        filled = cv2.resize(filled, (W, H), interpolation=cv2.INTER_LINEAR)
    out = img.copy()
    out[m > 0] = filled[m > 0]
    return out

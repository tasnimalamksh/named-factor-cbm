"""Box / crop helpers shared by perception, factors and the benchmark compositor."""
from __future__ import annotations

import numpy as np


def box_iou(a, b) -> np.ndarray:
    """IoU between boxes a (N,4) and b (M,4) in xyxy -> (N,M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[:, None, 0], b[None, :, 0])
    iy1 = np.maximum(a[:, None, 1], b[None, :, 1])
    ix2 = np.minimum(a[:, None, 2], b[None, :, 2])
    iy2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def pad_box(box, pad: float, W: int, H: int):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = x1 - pad * w, x2 + pad * w
    y1, y2 = y1 - pad * h, y2 + pad * h
    return [max(0, int(np.floor(x1))), max(0, int(np.floor(y1))),
            min(W, int(np.ceil(x2))), min(H, int(np.ceil(y2)))]


def crop(img: np.ndarray, box, pad: float = 0.0) -> np.ndarray:
    H, W = img.shape[:2]
    x1, y1, x2, y2 = pad_box(box, pad, W, H)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return img
    return img[y1:y2, x1:x2]


def union_box(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]

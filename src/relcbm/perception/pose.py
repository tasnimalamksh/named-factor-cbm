"""YOLO11-pose on the full image; detected skeletons matched to the GT person box by IoU."""
from __future__ import annotations

import numpy as np

from .geometry import box_iou


class PoseEstimator:
    def __init__(self, weights: str = "weights/yolo11x-pose.pt", fallback: str = "weights/yolov8x-pose.pt",
                 device="cuda"):
        import os

        from ultralytics import YOLO

        from ..utils import resolve

        def load(w):
            p = resolve(w)
            p.parent.mkdir(parents=True, exist_ok=True)
            cwd = os.getcwd()
            os.chdir(p.parent)          # ultralytics downloads known assets into the CWD
            try:
                return YOLO(p.name)
            finally:
                os.chdir(cwd)

        try:
            self.model = load(weights)
            self.name = os.path.basename(weights)
        except Exception as e:  # pragma: no cover - network / weight issues
            print(f"[pose] {weights} unavailable ({e}); falling back to {fallback}")
            self.model = load(fallback)
            self.name = os.path.basename(fallback)
        self.device = device

    def detect(self, image_paths, batch: int = 16):
        """Yield (boxes (n,4), kpts (n,17,3)) per image."""
        for i in range(0, len(image_paths), batch):
            res = self.model.predict(image_paths[i:i + batch], device=self.device, verbose=False,
                                     conf=0.1, iou=0.6, max_det=50)
            for r in res:
                if r.keypoints is None or len(r.boxes) == 0:
                    yield np.zeros((0, 4)), np.zeros((0, 17, 3))
                else:
                    yield r.boxes.xyxy.cpu().numpy(), r.keypoints.data.cpu().numpy()


def match_to_gt(gt_box, det_boxes, det_kpts, min_iou: float):
    """Argmax-IoU matching; returns (kpts (17,3), matched_box (4,), iou)."""
    if len(det_boxes) == 0:
        return np.zeros((17, 3), np.float32), np.zeros(4, np.float32), 0.0
    ious = box_iou(np.asarray(gt_box)[None], det_boxes)[0]
    j = int(np.argmax(ious))
    if ious[j] < min_iou:
        return np.zeros((17, 3), np.float32), np.zeros(4, np.float32), float(ious[j])
    return det_kpts[j].astype(np.float32), det_boxes[j].astype(np.float32), float(ious[j])


def normalize_keypoints(kpts: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Translate by person-box top-left, scale by person-box height H. kpts (N,17,3)."""
    out = kpts.copy().astype(np.float32)
    H = np.maximum(boxes[:, 3] - boxes[:, 1], 1.0)
    out[..., 0] = (kpts[..., 0] - boxes[:, None, 0]) / H[:, None]
    out[..., 1] = (kpts[..., 1] - boxes[:, None, 1]) / H[:, None]
    return out

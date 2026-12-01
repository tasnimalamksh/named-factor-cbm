"""Interacting-object localisation (OWLv2) and segmentation (SAM-2).

The datasets have no object boxes. One OWLv2 pass per image scores every predicted box
against every object-category query; from that single pass we derive
  * obj_agnostic     - best box over ALL queries near the person (deployable; headline)
  * obj_oracle_query - best box over the GT class's queries (oracle ablations only)
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from .geometry import box_iou


class OWLv2:
    def __init__(self, model_id: str, queries: list[str], device="cuda"):
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id, dtype=torch.float16).to(device).eval()
        self.device = device
        self.queries = queries
        tok = self.processor(text=[queries], return_tensors="pt")
        self._text = {k: v.to(device) for k, v in tok.items()}

    @torch.no_grad()
    def __call__(self, image: Image.Image):
        """Returns boxes (n,4) xyxy in image pixels and per-query scores (n, n_queries)."""
        W, H = image.size
        px = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device, torch.float16)
        out = self.model(pixel_values=px, **self._text)
        logits = out.logits[0].float().sigmoid().cpu().numpy()          # (n_boxes, n_queries)
        cxcywh = out.pred_boxes[0].float().cpu().numpy()                 # normalised to padded square
        S = max(W, H)                                                    # OWLv2 pads bottom/right to square
        boxes = np.stack([(cxcywh[:, 0] - cxcywh[:, 2] / 2) * S, (cxcywh[:, 1] - cxcywh[:, 3] / 2) * S,
                          (cxcywh[:, 0] + cxcywh[:, 2] / 2) * S, (cxcywh[:, 1] + cxcywh[:, 3] / 2) * S], 1)
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, W)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, H)
        keep = ((boxes[:, 2] - boxes[:, 0]) > 2) & ((boxes[:, 3] - boxes[:, 1]) > 2)
        return boxes[keep], logits[keep]


def select_object(person_box, boxes, scores, query_idx, thr, max_center_dist_H, max_person_iou):
    """Pick the best-scoring box (restricted to `query_idx` queries) near the person.
    Returns (box, score, category_index) or None."""
    if len(boxes) == 0 or len(query_idx) == 0:
        return None
    s = scores[:, query_idx]
    best_q = s.argmax(1)
    best_s = s.max(1)
    px1, py1, px2, py2 = person_box
    Hp = max(py2 - py1, 1.0)
    pc = np.array([(px1 + px2) / 2, (py1 + py2) / 2])
    bc = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    near = np.linalg.norm(bc - pc, axis=1) < max_center_dist_H * Hp
    not_person = box_iou(np.asarray(person_box)[None], boxes)[0] < max_person_iou
    ok = near & not_person & (best_s >= thr)
    if not ok.any():
        return None
    j = int(np.argmax(np.where(ok, best_s, -1)))
    return boxes[j].astype(np.float32), float(best_s[j]), int(query_idx[best_q[j]])


class SAM2Segmenter:
    """Box-prompted SAM-2 (transformers port). Falls back to box masks if unavailable."""

    def __init__(self, model_id: str, device="cuda"):
        self.device = device
        try:
            from transformers import Sam2Model, Sam2Processor

            self.processor = Sam2Processor.from_pretrained(model_id)
            self.model = Sam2Model.from_pretrained(model_id).to(device).eval()
            self.ok = True
        except Exception as e:  # pragma: no cover
            print(f"[sam2] unavailable ({e}); using box masks")
            self.ok = False

    @torch.no_grad()
    def __call__(self, image: Image.Image, boxes) -> list[np.ndarray]:
        W, H = image.size
        if len(boxes) == 0:
            return []
        if not self.ok:
            return [_box_mask(b, W, H) for b in boxes]
        inputs = self.processor(images=image, input_boxes=[[list(map(float, b)) for b in boxes]],
                                return_tensors="pt").to(self.device)
        out = self.model(**inputs, multimask_output=False)
        masks = self.processor.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"].cpu())[0]
        masks = masks.numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]
        res = []
        for b, m in zip(boxes, masks):
            m = m > 0
            if m.sum() < 4:      # degenerate mask -> box
                m = _box_mask(b, W, H)
            res.append(m)
        return res


def _box_mask(b, W, H):
    m = np.zeros((H, W), bool)
    x1, y1, x2, y2 = [int(round(v)) for v in b]
    m[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = True
    return m

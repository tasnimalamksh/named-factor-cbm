"""Assemble the 227-factor vector  [pose 11 | relation 13 | object 63 | scene 140]."""
from __future__ import annotations

import numpy as np

from ..utils import load_yaml, resolve
from .pose_predicates import batch_pose_predicates
from .relation_predicates import mask_points, relation_predicates


def predicate_params(cfg):
    p = load_yaml(resolve(cfg["factors"]["predicates"]))
    return p.get("pose", {}), p.get("relation", {})


def phrase_scores(emb, text, valid=None, scale=100.0):
    """Logit-scaled cosine; rows with valid=False are zero."""
    s = scale * np.asarray(emb, np.float32) @ np.asarray(text, np.float32).T
    if valid is not None:
        s[~np.asarray(valid, bool)] = 0.0
    return s.astype(np.float32)


def object_factors(emb_obj, text_cat, text_aff, valid, scale=100.0):
    return np.concatenate([phrase_scores(emb_obj, text_cat, valid, scale),
                           phrase_scores(emb_obj, text_aff, valid, scale)], 1)


def relation_factors(kpts_norm, person_boxes, obj_boxes, obj_masks, obj_valid, rel_params, conf_thr=0.3):
    """obj_masks: list of (H,W) bool or None per instance."""
    vals = []
    for kp, pb, ob, m, v in zip(kpts_norm, person_boxes, obj_boxes, obj_masks, obj_valid):
        pts = mask_points(m) if (v and m is not None and m.any()) else np.zeros((0, 2), np.float32)
        vals.append(relation_predicates(kp, pb, ob, pts, bool(v), rel_params, conf_thr)[0])
    return np.stack(vals).astype(np.float32)


def pose_factors(kpts_norm, pose_params, conf_thr=0.3):
    return batch_pose_predicates(kpts_norm, pose_params, conf_thr)

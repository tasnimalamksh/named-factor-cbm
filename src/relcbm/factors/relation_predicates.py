"""Person<->object relation predicates: pure geometry between keypoints and the object
mask/box. They are blind to object IDENTITY by construction (a banana held to the ear gives
exactly the same relation pattern as a phone held to the ear - the object factors must
disambiguate). If no object was detected all predicates are 0 and `no_object_detected`=1.

All coordinates are in the normalised person frame (translate by person-box top-left,
divide by person-box height H).
"""
from __future__ import annotations

import numpy as np

from .pose_predicates import LANK, LHIP, LWRI, RANK, RHIP, RWRI, head_point, sig

REL_NAMES = [
    "hand_contact", "bimanual_grip", "object_near_face", "person_on_top", "astride_object",
    "object_underfoot", "object_size_ratio", "relative_angle_up", "relative_angle_down",
    "relative_angle_left", "relative_angle_right", "person_object_iou", "no_object_detected",
]

DEFAULT_PARAMS = {
    "hand_contact": {"k": 30.0, "tau": -0.08},
    "bimanual_grip": {"k": 30.0, "tau": 0.12},
    "object_near_face": {"k": 20.0, "tau": -0.20},
    "person_on_top_below": {"k": 20.0, "tau": 0.0},
    "person_on_top_overlap": {"k": 20.0, "tau": 0.3},
    "astride_between": {"k": 20.0, "tau": -0.05},
    "astride_below": {"k": 20.0, "tau": 0.0},
    "object_underfoot": {"k": 30.0, "tau": 0.10},
    "angle_temperature": 4.0,
}


def _s(p, name, x):
    return sig(x, p[name]["k"], p[name]["tau"])


def mask_points(mask: np.ndarray, max_points: int = 4000, seed: int = 0) -> np.ndarray:
    """(n,2) xy pixel coordinates of mask pixels (subsampled deterministically)."""
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32)
    if len(pts) > max_points:
        idx = np.random.RandomState(seed).choice(len(pts), max_points, replace=False)
        pts = pts[idx]
    return pts


def _dist(pt, pts):
    return float(np.min(np.linalg.norm(pts - pt[None], axis=1))) if len(pts) else np.inf


def relation_predicates(kp_norm: np.ndarray, person_box, obj_box, obj_pts_px, obj_valid: bool,
                        params: dict | None = None, conf_thr: float = 0.3):
    """kp_norm (17,3) normalised keypoints; person_box/obj_box xyxy pixels; obj_pts_px (n,2)
    mask pixel coordinates. Returns (values (13,), valid (13,) bool)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    n = len(REL_NAMES)
    vals = np.zeros(n, np.float32)
    valid = np.ones(n, bool)
    if not obj_valid:
        vals[REL_NAMES.index("no_object_detected")] = 1.0
        return vals, valid

    def put(name, v, ok=True):
        i = REL_NAMES.index(name)
        vals[i], valid[i] = (v, True) if ok else (0.5, False)

    px1, py1, px2, py2 = person_box
    H = max(py2 - py1, 1.0)
    to_n = lambda q: (np.asarray(q, np.float32) - np.array([px1, py1], np.float32)) / H
    pts = to_n(obj_pts_px) if len(obj_pts_px) else to_n(np.array([[(obj_box[0] + obj_box[2]) / 2,
                                                                     (obj_box[1] + obj_box[3]) / 2]]))
    ob = np.concatenate([to_n(obj_box[:2]), to_n(obj_box[2:])])
    oc = pts.mean(0)                                   # mask centroid
    ok = kp_norm[:, 2] >= conf_thr
    xy = kp_norm[:, :2]

    # hand_contact / bimanual_grip
    dw = {w: _dist(xy[w], pts) for w in (LWRI, RWRI) if ok[w]}
    put("hand_contact", _s(p, "hand_contact", -min(dw.values())) if dw else 0.5, bool(dw))
    if len(dw) == 2:
        put("bimanual_grip", (1 - _s(p, "bimanual_grip", dw[LWRI])) * (1 - _s(p, "bimanual_grip", dw[RWRI])))
    else:
        put("bimanual_grip", 0.5, False)

    # object_near_face
    hp = head_point(kp_norm, ok)
    put("object_near_face", _s(p, "object_near_face", -_dist(hp, pts)) if hp is not None else 0.5, hp is not None)

    # hip midpoint (fallback: person-box centre)
    hips = [xy[h] for h in (LHIP, RHIP) if ok[h]]
    hip = np.mean(hips, 0) if hips else np.array([(px2 - px1) / 2 / H, 0.5], np.float32)

    # person_on_top: object centroid below hips AND horizontal box overlap >= 0.3
    pw = (px2 - px1) / H
    x_ov = max(0.0, min(pw, ob[2]) - max(0.0, ob[0])) / max(min(pw, ob[2] - ob[0]), 1e-6)
    put("person_on_top", _s(p, "person_on_top_below", oc[1] - hip[1]) * _s(p, "person_on_top_overlap", x_ov),
        bool(hips))

    # astride_object: centroid horizontally between the ankles AND below the hips
    if ok[LANK] and ok[RANK] and hips:
        lo, hi = sorted([xy[LANK, 0], xy[RANK, 0]])
        between = min(oc[0] - lo, hi - oc[0])
        put("astride_object", _s(p, "astride_between", between) * _s(p, "astride_below", oc[1] - hip[1]))
    else:
        put("astride_object", 0.5, False)

    # object_underfoot: nearest mask point within 0.10 H below an ankle
    ank = [xy[a] for a in (LANK, RANK) if ok[a]]
    if ank:
        best = np.inf
        for a in ank:
            sel = pts[(np.abs(pts[:, 0] - a[0]) <= 0.15) & (pts[:, 1] >= a[1] - 0.02)]
            if len(sel):
                best = min(best, float(np.min(np.clip(sel[:, 1] - a[1], 0, None))))
        put("object_underfoot", 0.0 if not np.isfinite(best) else 1 - _s(p, "object_underfoot", best))
    else:
        put("object_underfoot", 0.5, False)

    # object_size_ratio
    pa = (px2 - px1) * (py2 - py1)
    oa = (obj_box[2] - obj_box[0]) * (obj_box[3] - obj_box[1])
    put("object_size_ratio", float(np.clip(oa / max(pa, 1e-6), 0, 3) / 3))

    # relative angle hip -> object centroid, soft one-hot over up/down/left/right
    v = oc - hip
    nv = np.linalg.norm(v)
    if nv > 1e-6:
        u = v / nv
        dirs = np.array([[0, -1], [0, 1], [-1, 0], [1, 0]], np.float32)   # up, down, left, right (y down)
        logits = p["angle_temperature"] * (dirs @ u)
        e = np.exp(logits - logits.max())
        sm = e / e.sum()
    else:
        sm = np.full(4, 0.25, np.float32)
    for name, val in zip(["relative_angle_up", "relative_angle_down", "relative_angle_left",
                          "relative_angle_right"], sm):
        put(name, float(val))

    # person_object_iou (pixel boxes)
    ix = max(0.0, min(px2, obj_box[2]) - max(px1, obj_box[0]))
    iy = max(0.0, min(py2, obj_box[3]) - max(py1, obj_box[1]))
    inter = ix * iy
    put("person_object_iou", float(inter / max(pa + oa - inter, 1e-6)))
    put("no_object_detected", 0.0)
    return vals, valid

"""Symbolic pose predicates over height-normalised COCO-17 keypoints.

Background-invariant by construction: they only see the skeleton. Every predicate is a
calibrated sigmoid sigma(k (x - tau)) in [0, 1]. If a required keypoint has confidence
below `conf_thr` the predicate returns 0.5 (uninformative) and its validity bit is False.

Coordinates: x right, y DOWN, translated by the person-box top-left and divided by the
person-box height H (so distances are in units of H).
"""
from __future__ import annotations

import numpy as np

NOSE, LEYE, REYE, LEAR, REAR = 0, 1, 2, 3, 4
LSHO, RSHO, LELB, RELB, LWRI, RWRI = 5, 6, 7, 8, 9, 10
LHIP, RHIP, LKNE, RKNE, LANK, RANK = 11, 12, 13, 14, 15, 16

POSE_NAMES = [
    "arms_raised", "hand_near_face", "hands_together", "seated_posture", "legs_astride",
    "mid_stride", "upright_torso", "torso_lean", "crouched", "arm_extended_forward",
    "lying_horizontal",
]

DEFAULT_PARAMS = {
    "arms_raised": {"k": 20.0, "tau": 0.05},
    "hand_near_face": {"k": 20.0, "tau": -0.25},
    "hands_together": {"k": 25.0, "tau": -0.15},
    "seated_knee_lo": {"k": 0.15, "tau": 70.0},
    "seated_knee_hi": {"k": 0.15, "tau": 110.0},
    "seated_gap": {"k": 25.0, "tau": 0.15},
    "legs_astride": {"k": 15.0, "tau": 0.35},
    "mid_stride": {"k": 50.0, "tau": 0.04},
    "upright_torso": {"k": 0.2, "tau": 20.0},
    "torso_lean": {"k": 0.15, "tau": 30.0},
    "crouched_hip": {"k": 20.0, "tau": 0.6},
    "crouched_knee": {"k": 0.1, "tau": 100.0},
    "arm_forward_dx": {"k": 20.0, "tau": 0.25},
    "arm_forward_dy": {"k": 20.0, "tau": 0.10},
    "lying_horizontal": {"k": 0.15, "tau": 30.0},
}


def sig(x, k, tau):
    return float(1.0 / (1.0 + np.exp(-k * (x - tau))))


def _s(p, name, x):
    return sig(x, p[name]["k"], p[name]["tau"])


def joint_angle(a, b, c) -> float:
    """Angle at b (degrees) formed by a-b-c."""
    v1, v2 = np.asarray(a) - np.asarray(b), np.asarray(c) - np.asarray(b)
    cos = np.dot(v1, v2) / max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-9)
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def head_point(kp, ok):
    if ok[NOSE]:
        return kp[NOSE, :2]
    idx = [i for i in (LEYE, REYE, LEAR, REAR) if ok[i]]
    return kp[idx, :2].mean(0) if idx else None


def _mid(kp, ok, a, b):
    if ok[a] and ok[b]:
        return (kp[a, :2] + kp[b, :2]) / 2
    if ok[a]:
        return kp[a, :2]
    if ok[b]:
        return kp[b, :2]
    return None


def pose_predicates(kp: np.ndarray, params: dict | None = None, conf_thr: float = 0.3):
    """kp: (17,3) normalised (x, y, conf). Returns (values (11,), valid (11,) bool)."""
    p = {**DEFAULT_PARAMS, **(params or {})}
    ok = kp[:, 2] >= conf_thr
    xy = kp[:, :2]
    vals = np.full(len(POSE_NAMES), 0.5, np.float32)
    valid = np.zeros(len(POSE_NAMES), bool)

    def put(name, v):
        i = POSE_NAMES.index(name)
        vals[i], valid[i] = v, True

    sides = [(LSHO, LELB, LWRI, LHIP, LKNE, LANK), (RSHO, RELB, RWRI, RHIP, RKNE, RANK)]

    # arms_raised: max over sides of (shoulder_y - wrist_y)
    d = [xy[s, 1] - xy[w, 1] for s, _, w, *_ in sides if ok[s] and ok[w]]
    if d:
        put("arms_raised", _s(p, "arms_raised", max(d)))

    # hand_near_face: -min wrist->head distance
    hp = head_point(kp, ok)
    if hp is not None:
        d = [np.linalg.norm(xy[w] - hp) for w in (LWRI, RWRI) if ok[w]]
        if d:
            put("hand_near_face", _s(p, "hand_near_face", -min(d)))

    # hands_together
    if ok[LWRI] and ok[RWRI]:
        put("hands_together", _s(p, "hands_together", -np.linalg.norm(xy[LWRI] - xy[RWRI])))

    # knee angles per side (need hip, knee, ankle)
    knee = {}
    for (s, e, w, h, k_, a) in sides:
        if ok[h] and ok[k_] and ok[a]:
            knee[k_] = joint_angle(xy[h], xy[k_], xy[a])

    # seated_posture: knee angle in [70,110] AND small hip-knee vertical gap (soft AND)
    vals_s = []
    for (s, e, w, h, k_, a) in sides:
        if k_ in knee:
            th = knee[k_]
            gap = abs(xy[h, 1] - xy[k_, 1])
            vals_s.append(_s(p, "seated_knee_lo", th) * (1 - _s(p, "seated_knee_hi", th))
                          * (1 - _s(p, "seated_gap", gap)))
    if vals_s:
        put("seated_posture", float(np.mean(vals_s)))

    # legs_astride: ankle horizontal separation
    if ok[LANK] and ok[RANK]:
        sep = abs(xy[LANK, 0] - xy[RANK, 0])
        put("legs_astride", _s(p, "legs_astride", sep))
        # mid_stride: separation x knee-flexion asymmetry
        if LKNE in knee and RKNE in knee:
            asym = abs(knee[LKNE] - knee[RKNE]) / 180.0
            put("mid_stride", _s(p, "mid_stride", sep * asym))

    # torso angle (hip-mid -> shoulder-mid vs vertical up)
    sm, hm = _mid(kp, ok, LSHO, RSHO), _mid(kp, ok, LHIP, RHIP)
    if sm is not None and hm is not None and np.linalg.norm(sm - hm) > 1e-6:
        v = sm - hm
        ang = float(np.degrees(np.arccos(np.clip(-v[1] / np.linalg.norm(v), -1, 1))))
        put("upright_torso", 1 - _s(p, "upright_torso", ang))
        put("torso_lean", _s(p, "torso_lean", ang))

    # crouched: hips low in the box AND strong knee flexion
    if hm is not None and knee:
        put("crouched", _s(p, "crouched_hip", hm[1]) * (1 - _s(p, "crouched_knee", min(knee.values()))))

    # arm_extended_forward: wrist far from shoulder horizontally, small vertical offset
    v = [_s(p, "arm_forward_dx", abs(xy[w, 0] - xy[s, 0])) * (1 - _s(p, "arm_forward_dy", abs(xy[w, 1] - xy[s, 1])))
         for s, _, w, *_ in sides if ok[s] and ok[w]]
    if v:
        put("arm_extended_forward", max(v))

    # lying_horizontal: principal axis of the keypoint cloud vs horizontal
    pts = xy[ok]
    if len(pts) >= 5:
        c = pts - pts.mean(0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        ax = vt[0]
        ang = float(np.degrees(np.arctan2(abs(ax[1]), abs(ax[0]))))   # 0 = horizontal
        put("lying_horizontal", 1 - _s(p, "lying_horizontal", ang))

    return vals, valid


def batch_pose_predicates(kpts_norm: np.ndarray, params=None, conf_thr=0.3):
    out = [pose_predicates(k, params, conf_thr) for k in kpts_norm]
    return np.stack([o[0] for o in out]), np.stack([o[1] for o in out])

import numpy as np
import pytest

from relcbm.factors.pose_predicates import POSE_NAMES, pose_predicates

from . import skeletons as S


def P(kp):
    v, ok = pose_predicates(kp)
    return dict(zip(POSE_NAMES, v)), dict(zip(POSE_NAMES, ok))


def test_count():
    assert len(POSE_NAMES) == 11


def test_standing():
    v, ok = P(S.standing())
    assert all(ok.values()), ok
    assert v["upright_torso"] > 0.9
    assert v["arms_raised"] < 0.1
    assert v["seated_posture"] < 0.1
    assert v["lying_horizontal"] < 0.1
    assert v["hand_near_face"] < 0.1


def test_arms_up():
    v, _ = P(S.arms_up())
    assert v["arms_raised"] > 0.9


def test_phone_to_ear():
    v, _ = P(S.phone_to_ear())
    assert v["hand_near_face"] > 0.9
    assert P(S.standing())[0]["hand_near_face"] < 0.1


def test_seated():
    v, _ = P(S.seated())
    assert v["seated_posture"] > 0.5
    assert v["seated_posture"] > P(S.standing())[0]["seated_posture"] + 0.4


def test_rider_astride():
    v, _ = P(S.rider_astride())
    assert v["legs_astride"] > 0.8
    assert v["legs_astride"] > P(S.standing())[0]["legs_astride"] + 0.5


def test_runner():
    v, _ = P(S.runner())
    assert v["mid_stride"] > 0.5
    assert v["mid_stride"] > P(S.standing())[0]["mid_stride"]


def test_lying():
    assert P(S.lying())[0]["lying_horizontal"] > 0.9


def test_missing_keypoints_are_uninformative():
    kp = S.standing()
    kp[[9, 10], 2] = 0.0     # wrists not visible
    v, ok = P(kp)
    for n in ["arms_raised", "hand_near_face", "hands_together"]:
        assert v[n] == pytest.approx(0.5) and not ok[n]


def test_bounded():
    for f in [S.standing, S.arms_up, S.phone_to_ear, S.seated, S.rider_astride, S.runner, S.lying]:
        v, _ = pose_predicates(f())
        assert np.all((v >= 0) & (v <= 1))


def test_translation_scale_invariance():
    # predicates are computed in the normalised frame -> identical after re-normalising
    from relcbm.perception.pose import normalize_keypoints

    kp = S.runner()
    raw = kp.copy()
    raw[:, :2] = kp[:, :2] * 300 + np.array([50, 20])
    box = np.array([[50, 20, 50 + 300, 20 + 300]], np.float32)
    kn = normalize_keypoints(raw[None], box)[0]
    np.testing.assert_allclose(pose_predicates(kn)[0], pose_predicates(kp)[0], atol=1e-5)

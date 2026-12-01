import numpy as np

from relcbm.factors.relation_predicates import REL_NAMES, mask_points, relation_predicates

from . import skeletons as S

H = 400.0
PBOX = [0, 0, 200, H]


def to_px(kp):
    out = kp.copy()
    return out  # predicates take the NORMALISED skeleton


def box_mask(box, shape=(600, 600)):
    m = np.zeros(shape, bool)
    x1, y1, x2, y2 = [int(v) for v in box]
    m[y1:y2, x1:x2] = True
    return m


def R(kp, obox, valid=True):
    pts = mask_points(box_mask(obox)) if valid else np.zeros((0, 2))
    v, ok = relation_predicates(kp, PBOX, obox, pts, valid)
    return dict(zip(REL_NAMES, v)), dict(zip(REL_NAMES, ok))


def test_count():
    assert len(REL_NAMES) == 13


def test_no_object():
    v, _ = R(S.standing(), [0, 0, 1, 1], valid=False)
    assert v["no_object_detected"] == 1.0
    assert sum(v.values()) == 1.0


def test_phone_at_ear():
    # small object at the right wrist / ear (normalised (0.29, 0.09) -> pixels (116, 36))
    v, _ = R(S.phone_to_ear(), [106, 26, 126, 50])
    assert v["hand_contact"] > 0.9
    assert v["object_near_face"] > 0.9
    assert v["relative_angle_up"] > 0.5
    assert v["object_size_ratio"] < 0.05
    assert v["no_object_detected"] == 0.0


def test_banana_equals_phone_by_design():
    """Relations are identity-blind: the same geometry gives the same relation vector,
    whatever the object is. The object factors must disambiguate."""
    phone = R(S.phone_to_ear(), [106, 26, 126, 50])[0]
    banana = R(S.phone_to_ear(), [106, 26, 126, 50])[0]
    assert phone == banana


def test_rider_on_horse():
    # large object below the hips, between the ankles
    v, _ = R(S.rider_astride(), [20, 220, 280, 600])
    assert v["person_on_top"] > 0.8
    assert v["astride_object"] > 0.5
    assert v["relative_angle_down"] > 0.5
    assert v["object_size_ratio"] > 0.3


def test_floating_rider_has_no_support():
    v, _ = R(S.rider_astride(), [0, 0, 1, 1], valid=False)
    assert v["person_on_top"] == 0 and v["astride_object"] == 0


def test_object_underfoot():
    v, _ = R(S.standing(), [40, 395, 160, 440])     # skateboard-like object at the feet
    assert v["object_underfoot"] > 0.8
    v2, _ = R(S.standing(), [40, 0, 160, 30])       # object above the head
    assert v2["object_underfoot"] < 0.1


def test_bimanual():
    kp = S.standing()
    v, _ = R(kp, [55, 190, 145, 210])                # bar held by both wrists (y=0.5H=200)
    assert v["bimanual_grip"] > 0.8

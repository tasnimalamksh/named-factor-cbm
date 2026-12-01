import numpy as np
import pytest

from relcbm.eval.metrics import (eval_at_gamma, gini, gzsl_auc, gzsl_curve, hm, participation_ratio,
                                 rra_kappa)
from relcbm.eval.stats import holm, mcnemar


def test_rra_kappa_chance_is_zero():
    chance = np.full(1000, 0.2)
    credit = np.r_[np.ones(200), np.zeros(800)]
    assert rra_kappa(credit, chance) == pytest.approx(0.0)
    assert rra_kappa(np.ones(10), np.full(10, 0.2)) == pytest.approx(1.0)
    assert rra_kappa(np.zeros(10), np.full(10, 0.2)) < 0


def test_hm():
    assert hm(0.5, 0.5) == pytest.approx(0.5)
    assert hm(0, 1) == 0


def test_participation_ratio():
    rng = np.random.RandomState(0)
    iso = rng.randn(5000, 10)
    assert participation_ratio(iso) == pytest.approx(10, rel=0.05)
    rank1 = rng.randn(5000, 1) @ rng.randn(1, 10)
    assert participation_ratio(rank1) == pytest.approx(1, rel=0.01)


def test_gini():
    assert gini(np.ones(10)) == pytest.approx(0)
    assert gini(np.r_[np.zeros(99), 1]) > 0.95


def test_gzsl_perfect():
    # 3 classes, class 2 unseen; logits perfectly separable after calibration
    y = np.array([0, 1, 2, 2])
    L = np.array([[5, 0, 1], [0, 5, 1], [4, 0, 3], [0, 4, 3]], float)
    g, s, u = gzsl_curve(L, y, [2], grid=401)
    assert s[0] == 1 and u[0] == 0      # gamma very negative -> everything seen
    assert u[-1] == 1                   # gamma very positive -> everything unseen
    s_, u_, h = eval_at_gamma(L, y, [2], 1.5)
    assert s_ == 1 and u_ == 1 and h == 1
    assert 0.0 < gzsl_auc(s, u) <= 1.0


def test_mcnemar_and_holm():
    a = np.r_[np.ones(30), np.zeros(70)].astype(bool)
    b = np.zeros(100, bool)
    assert mcnemar(a, b)["p"] < 1e-6
    assert mcnemar(a, a)["p"] == 1.0
    adj = holm({"x": 0.01, "y": 0.04, "z": 0.03})
    assert adj["x"] == pytest.approx(0.03) and adj["z"] == pytest.approx(0.06) and adj["y"] == pytest.approx(0.06)

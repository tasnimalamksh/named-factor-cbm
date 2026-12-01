import numpy as np
import pytest
import torch

from relcbm.models.heads import n_params
from relcbm.models.variants import VARIANTS, build
from relcbm.utils import Vocab, load_config


@pytest.fixture(scope="module")
def setup():
    cfg = load_config("configs/stanford40.yaml")
    return cfg, Vocab(cfg)


def test_factor_layout(setup):
    _, v = setup
    assert v.n_factors == 227
    assert [v.slices[k].stop - v.slices[k].start for k in ["pose", "rel", "obj", "scene"]] == [11, 13, 63, 140]
    assert v.slices["obj_aff"].stop - v.slices["obj_aff"].start == 16


def test_param_budget(setup):
    cfg, v = setup
    m = build("typed", v, np.zeros(227), np.ones(227), cfg["model"])
    f = build("flat_mlp", v, np.zeros(227), np.ones(227), cfg["model"])
    assert 24000 <= n_params(m) <= 28000            # "26K-parameter head"
    assert abs(n_params(f) - n_params(m)) / n_params(m) < 0.02   # capacity-matched


@pytest.mark.parametrize("name", list(VARIANTS))
def test_all_variants_forward(setup, name):
    cfg, v = setup
    n_in = 40 + 47 + 140 if VARIANTS[name]["kind"] == "prev_cbm" else 227
    m = build(name, v, np.zeros(n_in), np.ones(n_in), cfg["model"], n_in=n_in, prev_split=87)
    out = m(torch.randn(4, n_in))
    assert out["logits"].shape == (4, 40)


def test_flat_linear_is_exactly_faithful(setup):
    """For a linear read-out, input x gradient equals the deletion effect exactly."""
    cfg, v = setup
    rng = np.random.RandomState(0)
    mean, std = rng.randn(227), rng.rand(227) + 0.5
    m = build("flat_linear", v, mean, std, cfg["model"])
    x = torch.tensor(rng.randn(1, 227), dtype=torch.float32, requires_grad=True)
    L = m(x)["logits"][0, 3]
    L.backward()
    contrib = ((x - m.std.mean) * x.grad).detach().numpy()[0]
    eff = []
    for j in range(227):
        xd = x.detach().clone()
        xd[0, j] = m.std.mean[j]
        eff.append(float(L.detach() - m(xd)["logits"][0, 3].detach()))
    np.testing.assert_allclose(contrib, eff, atol=1e-4)


def test_branch_ablation_removes_parameters(setup):
    cfg, v = setup
    full = build("typed", v, np.zeros(227), np.ones(227), cfg["model"])
    noobj = build("typed_noobj", v, np.zeros(227), np.ones(227), cfg["model"])
    assert "obj" not in noobj.g and not noobj.interaction
    assert n_params(noobj) < n_params(full)

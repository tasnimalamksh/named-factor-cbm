import numpy as np

from relcbm.benchmark.compositor import choose_donor, paste, placement


def test_placement_longest_side_and_centre():
    x0, y0, w, h = placement([100, 100, 200, 150], (20, 40))     # asset h=20, w=40
    assert max(w, h) == 100                                       # longest side matches box longest side
    assert abs((x0 + w / 2) - 150) <= 1 and abs((y0 + h / 2) - 125) <= 1
    assert w / h == 2


def test_paste_inside_and_clipped():
    img = np.zeros((100, 100, 3), np.uint8)
    asset = np.full((10, 10, 4), 255, np.uint8)
    out, pb = paste(img, asset, [40, 40, 60, 60], feather_px=0)
    assert pb == [40, 40, 60, 60]
    assert out[50, 50].tolist() == [255, 255, 255]
    assert out[10, 10].tolist() == [0, 0, 0]
    out2, pb2 = paste(img, asset, [90, 90, 110, 110], feather_px=0)   # partially outside
    assert pb2 == [90, 90, 100, 100]


def test_feathering_softens_edges():
    img = np.zeros((100, 100, 3), np.uint8)
    asset = np.full((20, 20, 4), 255, np.uint8)
    out, _ = paste(img, asset, [30, 30, 70, 70], feather_px=4)
    assert out[50, 50, 0] > 240
    assert 0 < out[31, 50, 0] < 240


def test_donor_rules():
    cat2group = {"phone": "device", "banana": "edible", "apple": "edible", "horse": "ridable", "bike": "ridable"}
    assets = {c: [{"category": c, "source": f"{c}_{i}"} for i in range(3)] for c in cat2group}
    rng = np.random.RandomState(0)
    for _ in range(20):
        assert cat2group[choose_donor(rng, "horse", "ridable", assets, cat2group, "break")["category"]] != "ridable"
        d = choose_donor(rng, "horse", "ridable", assets, cat2group, "preserve")
        assert d["category"] == "bike"
        assert choose_donor(rng, "horse", "ridable", assets, cat2group, "identity")["category"] == "horse"
    assert choose_donor(rng, "phone", "device", assets, cat2group, "preserve") is None

"""Stage 72: effective dimensionality of the factor groups and the phrase-bank centering
experiment (post-hoc).

* participation-ratio effective rank per group (test factors), nominal dimension
* mean pairwise column correlation of the object and scene banks
* centering transforms of the CLIP phrase banks (object + scene): raw | row-center | softmax |
  center+z-score; the typed head is retrained (3 seeds) for each and IID accuracy reported.
-> results/<ds>/dimensionality.json
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import FactorData
from relcbm.eval.metrics import accuracy, mean_pairwise_corr, participation_ratio
from relcbm.models.train import predict, train_head
from relcbm.utils import base_parser, cfg_from_args, res_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
args = ap.parse_args()
cfg = cfg_from_args(args)
D = FactorData(cfg)
V = D.vocab
X = D.X["agnostic"]
te = D.idx["test"]
valid = D.obj_valid["agnostic"]

res = {"groups": {}}
for g in ["pose", "rel", "obj", "scene"]:
    Xg = X[te][:, V.slices[g]]
    if g == "obj":
        Xg = Xg[valid[te]]     # object factors are only defined when an object is detected
    res["groups"][g] = dict(nominal=V.slices[g].stop - V.slices[g].start, eff_rank=participation_ratio(Xg))
res["groups"]["all"] = dict(nominal=V.n_factors, eff_rank=participation_ratio(X[te]))
res["obj_mean_corr"] = mean_pairwise_corr(X[te][valid[te]][:, V.slices["obj"]])
res["scene_mean_corr"] = mean_pairwise_corr(X[te][:, V.slices["scene"]])


def transform(X, kind):
    X = X.copy()
    for g in ["obj", "scene"]:
        sl = V.slices[g]
        B = X[:, sl]
        rows = valid if g == "obj" else np.ones(len(X), bool)
        if kind == "row_center":
            B[rows] = B[rows] - B[rows].mean(1, keepdims=True)
        elif kind == "softmax":
            e = np.exp(B[rows] - B[rows].max(1, keepdims=True))
            B[rows] = e / e.sum(1, keepdims=True)
        elif kind == "center_z":
            B[rows] = B[rows] - B[rows].mean(1, keepdims=True)
            tr = D.idx["train"]
            mu, sd = B[tr].mean(0), B[tr].std(0) + 1e-6
            B[rows] = (B[rows] - mu) / sd
        X[:, sl] = B
    return X


res["centering"] = {}
for kind in ["raw", "row_center", "softmax", "center_z"]:
    Xt = X if kind == "raw" else transform(X, kind)
    accs = []
    for s in args.seeds:
        m, _, _ = train_head("typed", V, cfg, Xt[D.idx["train"]], D.y[D.idx["train"]], Xt[D.idx["val"]],
                             D.y[D.idx["val"]], seed=s, obj_valid_tr=valid[D.idx["train"]])
        accs.append(accuracy(predict(m, Xt[te]), D.y[te]))
    res["centering"][kind] = dict(obj_eff_rank=participation_ratio(Xt[te][valid[te]][:, V.slices["obj"]]),
                                  scene_eff_rank=participation_ratio(Xt[te][:, V.slices["scene"]]),
                                  iid_acc=float(np.mean(accs)), iid_acc_sd=float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0)
    print(kind, res["centering"][kind], flush=True)
save_json(res, res_dir(cfg) / "dimensionality.json")
print({g: round(v["eff_rank"], 2) for g, v in res["groups"].items()})

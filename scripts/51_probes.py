"""Stage 51: black-box reference probes on raw CLIP crops (deterministic, single fit).

* crop-concat logreg : logistic regression on [person_crop ; full] CLIP embeddings
* crop-PCA probe     : same, PCA-reduced so the probe has ~ the typed head's #params
* CLIP zero-shot     : action phrases scored on the person crop
-> results/<ds>/probes.json
"""
import _bootstrap  # noqa: F401

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

from relcbm.eval.stats import bootstrap_ci
from relcbm.models.variants import typed_param_count
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, res_dir, save_json

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
vocab = Vocab(cfg)
fd = feat_dir(cfg)
clip = np.load(fd / "clip.npz", allow_pickle=True)
fac = np.load(fd / "factors.npz", allow_pickle=True)
y, split = fac["label"].astype(int), fac["split"]
Z = np.concatenate([clip["emb_person"], clip["emb_full"]], 1).astype(np.float32)
tr, va, te = (split == "train"), (split == "val"), (split == "test")


def fit(Xtr, ytr, Xva, yva):
    best = None
    for C in [0.1, 1.0, 10.0]:
        m = LogisticRegression(C=C, max_iter=3000).fit(Xtr, ytr)
        a = (m.predict(Xva) == yva).mean()
        if best is None or a > best[0]:
            best = (a, C, m)
    return best[2], best[1]


res = {}
m, C = fit(Z[tr], y[tr], Z[va], y[va])
corr = m.predict(Z[te]) == y[te]
res["crop_concat_logreg"] = dict(acc=float(corr.mean()), C=C, n_params=int(m.coef_.size + m.intercept_.size),
                                 ci95=bootstrap_ci(np.mean, corr, n_boot=cfg["benchmark"]["n_boot"]))
target = typed_param_count(vocab, cfg["model"])
d = int(min(max(2, target // vocab.n_classes - 1), tr.sum() - 1, Z.shape[1]))
pca = PCA(d, random_state=0).fit(Z[tr])
m, C = fit(pca.transform(Z[tr]), y[tr], pca.transform(Z[va]), y[va])
corr = m.predict(pca.transform(Z[te])) == y[te]
res["crop_pca_probe"] = dict(acc=float(corr.mean()), C=C, pca_dim=d, n_params=int(m.coef_.size + m.intercept_.size),
                             target_params=target, ci95=bootstrap_ci(np.mean, corr, n_boot=cfg["benchmark"]["n_boot"]))
zs = clip["emb_person"].astype(np.float32) @ clip["text_action"].astype(np.float32).T
res["clip_zero_shot"] = dict(acc=float((zs[te].argmax(1) == y[te]).mean()))
save_json(res, res_dir(cfg) / "probes.json")
print({k: round(v["acc"], 3) for k, v in res.items()})

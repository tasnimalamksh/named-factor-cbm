"""Stage 71: faithfulness of factor attributions.

contribution_j = input x gradient of the predicted-class logit (in standardised factor space)
effect_j       = logit drop when factor j is deleted (set to its training mean == standardised 0)
faith          = mean over test instances of Spearman(contribution, effect) (also per branch)
top3/rand3     = |logit drop| deleting the top-3 contributing factors vs 3 random factors
gini           = Gini of per-factor mean |contribution| (selectivity of the head)
-> results/<ds>/faithfulness.json
"""
import _bootstrap  # noqa: F401

import numpy as np
import torch

from relcbm.data.cache import FactorData, ckpt_path, load_ckpt
from relcbm.eval.metrics import gini, mean_spearman
from relcbm.utils import base_parser, cfg_from_args, res_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--variants", nargs="+", default=["typed", "typed_linear", "typed_nogate", "flat_mlp", "flat_linear"])
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--max-instances", type=int, default=1000)
args = ap.parse_args()
cfg = cfg_from_args(args)
D = FactorData(cfg)
V = D.vocab
seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]


def attributions(model, X):
    x = torch.tensor(X, dtype=torch.float32, requires_grad=True)
    L = model(x)["logits"]
    t = L.argmax(1)
    L.gather(1, t[:, None]).sum().backward()
    contrib = ((x - model.std.mean) * x.grad).detach().numpy()
    base = L.detach().gather(1, t[:, None]).squeeze(1).numpy()
    return contrib, t.numpy(), base


@torch.no_grad()
def deletion_effects(model, X, t, base):
    N, F = X.shape
    mean = model.std.mean.numpy()
    eff = np.zeros((N, F), np.float32)
    for i in range(N):
        Xd = np.repeat(X[i:i + 1], F, 0)
        Xd[np.arange(F), np.arange(F)] = mean
        eff[i] = base[i] - model(torch.from_numpy(Xd))["logits"][:, t[i]].numpy()
    return eff


@torch.no_grad()
def group_delete(model, X, t, base, sel):
    Xd = X.copy()
    mean = model.std.mean.numpy()
    for i, cols in enumerate(sel):
        Xd[i, cols] = mean[cols]
    L = model(torch.from_numpy(Xd))["logits"].numpy()
    return np.abs(base - L[np.arange(len(t)), t])


res = {}
Xte, _ = D.get("typed", "test")
rng = np.random.RandomState(0)
sub = np.sort(rng.choice(len(Xte), min(args.max_instances, len(Xte)), replace=False))
Xs = Xte[sub].astype(np.float32)
for name in args.variants:
    if not ckpt_path(cfg, name, seeds[0]).exists():
        print(f"skip {name}: no checkpoint")
        continue
    rows = []
    for s in seeds:
        m = load_ckpt(cfg, V, name, s)
        c, t, base = attributions(m, Xs)
        e = deletion_effects(m, Xs, t, base)
        rec = dict(seed=s, faith=mean_spearman(c, e))
        for b in ["pose", "rel", "obj", "scene"]:
            sl = V.slices[b]
            rec[f"faith_{b}"] = mean_spearman(c[:, sl], e[:, sl])
        top3 = np.argsort(-c, 1)[:, :3]
        r3 = np.stack([rng.choice(V.n_factors, 3, replace=False) for _ in range(len(Xs))])
        d_top, d_rand = group_delete(m, Xs, t, base, top3), group_delete(m, Xs, t, base, r3)
        rec["top3_drop"], rec["rand3_drop"] = float(d_top.mean()), float(d_rand.mean())
        rec["top3_over_rand3"] = float(d_top.mean() / max(d_rand.mean(), 1e-9))
        rec["gini"] = gini(np.abs(c).mean(0))
        rows.append(rec)
        print(f"[{name} s{s}] faith {rec['faith']:.3f} top3/rand3 {rec['top3_over_rand3']:.1f} gini {rec['gini']:.3f}",
              flush=True)
    res[name] = {k: dict(mean=float(np.nanmean([r[k] for r in rows])),
                         sd=float(np.nanstd([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0)
                 for k in rows[0] if k != "seed"}
save_json(dict(n_instances=len(Xs), seeds=seeds, results=res), res_dir(cfg) / "faithfulness.json")

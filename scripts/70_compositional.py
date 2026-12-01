"""Stage 70: compositional generalisation to held-out verb-object pairs (H2).

For each pre-registered group (configs/compositional_splits.yaml) and each order, one class
is held out of training entirely. Its logit is COMPOSED from the sibling's verb weights and
the held-out object's factors:
      l_held(x) = l_sibling( pi(x) )
where pi swaps the object-category factor columns of the sibling's objects with those of
the held-out class's objects (pairwise, canonical first). This definition is identical for
every head (typed or flat), so the comparison is fair.

Evaluation follows generalised zero-shot learning with calibrated stacking: a constant gamma
is subtracted from seen-class scores; gamma is selected on the VALIDATION split (never on
test) to maximise the seen-unseen harmonic mean (HM). Also reported: GZSL-AUC (area under
the seen-unseen curve), the naive uncalibrated top-1, top-5 (with its chance floor 5/C) and
within-group binary accuracy.  -> results/<ds>/compositional.json
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import FactorData
from relcbm.eval.metrics import eval_at_gamma, gamma_at_best_hm, gzsl_auc, gzsl_curve, topk_acc
from relcbm.models.train import predict, train_head
from relcbm.utils import base_parser, cfg_from_args, load_yaml, res_dir, resolve, save_json

ap = base_parser(__doc__)
ap.add_argument("--variants", nargs="+", default=["typed", "flat_mlp"])
ap.add_argument("--seeds", nargs="+", type=int, default=None)
args = ap.parse_args()
cfg = cfg_from_args(args)
D = FactorData(cfg)
V = D.vocab
seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
groups = load_yaml(resolve("configs/compositional_splits.yaml"))[cfg["dataset"]]


def swap_perm(sib, held):
    """Column permutation pi swapping sibling-object and held-out-object category factors."""
    perm = np.arange(V.n_factors)
    for a, b in zip(V.class_objects[sib], V.class_objects[held]):
        ia, ib = V.cat_factor_index(a), V.cat_factor_index(b)
        perm[ia], perm[ib] = ib, ia
    return perm


def composed_logits(model, X, held_i, sib_i, perm):
    L = predict(model, X)
    L[:, held_i] = predict(model, X[:, perm])[:, sib_i]
    return L


rows = []
for name in args.variants:
    for g in groups:
        for held, sib in [(g[0], g[1]), (g[1], g[0])]:
            hi, si = V.classes.index(held), V.classes.index(sib)
            perm = swap_perm(sib, held)
            for s in seeds:
                Xtr, ytr = D.get(name, "train")
                Xva, yva = D.get(name, "val")
                Xte, yte = D.get(name, "test")
                m, _, _ = train_head(name, V, cfg, Xtr, ytr, Xva, yva, seed=s, exclude=[hi],
                                     obj_valid_tr=D.obj_valid["agnostic"][D.idx["train"]])
                Lva = composed_logits(m, Xva, hi, si, perm)
                Lte = composed_logits(m, Xte, hi, si, perm)
                gv, sv, uv = gzsl_curve(Lva, yva, [hi], cfg["compositional"]["calib_grid"])
                gamma = gamma_at_best_hm(gv, sv, uv) if (yva == hi).any() else 0.0
                s_acc, u_acc, hm_ = eval_at_gamma(Lte, yte, [hi], gamma)
                gt, st_, ut = gzsl_curve(Lte, yte, [hi], cfg["compositional"]["calib_grid"])
                u = yte == hi
                pair = np.isin(yte, [hi, si])
                rows.append(dict(variant=name, held=held, sibling=sib, seed=s, gamma=gamma, seen_acc=s_acc,
                                 unseen_acc=u_acc, hm=hm_, gzsl_auc=gzsl_auc(st_, ut),
                                 naive_top1_unseen=float((Lte[u].argmax(1) == hi).mean()),
                                 top5_unseen=topk_acc(Lte[u], yte[u], 5),
                                 within_group_acc=float(((Lte[pair][:, hi] > Lte[pair][:, si]) == (yte[pair] == hi)).mean()),
                                 n_unseen_test=int(u.sum())))
                r = rows[-1]
                print(f"[{name}] held {held:<22} s{s} HM {r['hm']:.3f} AUC {r['gzsl_auc']:.3f} "
                      f"top5 {r['top5_unseen']:.3f} pair {r['within_group_acc']:.3f}", flush=True)

summary = {}
for name in args.variants:
    rs = [r for r in rows if r["variant"] == name]
    keys = ["hm", "gzsl_auc", "seen_acc", "unseen_acc", "naive_top1_unseen", "top5_unseen", "within_group_acc"]
    # mean over groups x orders within each seed, then mean/sd over seeds
    per_seed = {k: [np.mean([r[k] for r in rs if r["seed"] == s]) for s in seeds] for k in keys}
    summary[name] = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
                     for k, v in per_seed.items()}
save_json(dict(groups=groups, seeds=seeds, top5_floor=5 / V.n_classes, summary=summary, runs=rows),
          res_dir(cfg) / "compositional.json")
print({k: round(v["hm"]["mean"], 3) for k, v in summary.items()})

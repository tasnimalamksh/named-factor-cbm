"""Stage 62: evaluate trained heads on the relational-shift benchmark.

Metrics (per variant, per seed; summarised as mean ± seed-SD):
  RRA_kappa  primary, chance-corrected relational-redirection accuracy on BREAK
  break      class-flip rate under break
  artifact   class-flip rate under the identity swap (compositing-artifact control)
  break_corr break - artifact
  preserve   preserve-retention: re-predicted class's canonical object is in the donor's
             (= original) affordance group; strict: re-predicted class == donor's class
  FoM        HM(RRA_kappa, preserve)
  flip_or_flag (support) fraction of originally-correct object-dependent predictions that
             change class or raise support_inconsistent
Default reporting uses the OWLv2-non-degenerate subset; unfiltered numbers are also stored.
-> results/<ds>/relshift.json, per-instance arrays in results/<ds>/relshift/
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import ckpt_path, load_ckpt
from relcbm.eval.metrics import fom, rra_kappa
from relcbm.models.train import predict_all
from relcbm.models.variants import VARIANTS
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, res_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--variants", nargs="+", default=["typed", "flat_mlp", "flat_linear", "typed_noint",
                                                    "typed_nogate", "object_only", "prev_cbm"])
ap.add_argument("--seeds", nargs="+", type=int, default=None)
args = ap.parse_args()
cfg = cfg_from_args(args)
vocab = Vocab(cfg)
seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
B = np.load(feat_dir(cfg) / "relshift.npz", allow_pickle=True)
fac = np.load(feat_dir(cfg) / "factors.npz", allow_pickle=True)
y = fac["label"][B["elig"]].astype(int)
C = vocab.n_classes
class_group = np.array([vocab.class_group[c] or "" for c in vocab.classes], object)
obj_dep = np.array([vocab.canonical[c] is not None for c in vocab.classes])
own_group = class_group[y]
cat_to_class = {vocab.canonical[c]: k for k, c in enumerate(vocab.classes) if vocab.canonical[c]}
out_dir = res_dir(cfg) / "relshift"
out_dir.mkdir(parents=True, exist_ok=True)

sets = {}
for c in ["break", "preserve", "identity"]:
    ok = B[f"{c}_ok"]
    sets[c] = {"nondeg": ok & ~B[f"{c}_deg_owl"], "unfiltered": ok}
donor_group = {c: np.array([vocab.cat2group[vocab.categories[d]] if d >= 0 else "" for d in B[f"{c}_donor_cat"]],
                           object) for c in ["break", "preserve"]}
chance = np.array([len(vocab.classes_in_group(g)) / C if g else 0.0 for g in donor_group["break"]])


def metrics_for(P, sup_flag, subset):
    m = {}
    sb = sets["break"][subset]
    credit = (class_group[P["break"]] == donor_group["break"]) & sb
    m["rra_kappa"] = rra_kappa(credit[sb], chance[sb])
    m["break"] = float((P["break"] != P["orig"])[sb].mean()) if sb.any() else np.nan
    si = sets["identity"][subset]
    m["artifact"] = float((P["identity"] != P["orig"])[si].mean()) if si.any() else np.nan
    m["break_corr"] = m["break"] - m["artifact"]
    sp = sets["preserve"][subset]
    m["preserve"] = float((class_group[P["preserve"]] == own_group)[sp].mean()) if sp.any() else np.nan
    strict_t = np.array([cat_to_class.get(vocab.categories[d], -1) if d >= 0 else -1 for d in B["preserve_donor_cat"]])
    m["preserve_strict"] = float((P["preserve"] == strict_t)[sp].mean()) if sp.any() else np.nan
    m["fom"] = fom(m["rra_kappa"], m["preserve"])
    m["orig_acc"] = float((P["orig"] == y).mean())
    corr = (P["orig"] == y) & obj_dep[y]
    flip = P["support"] != P["orig"]
    flag = sup_flag if sup_flag is not None else np.zeros_like(flip)
    m["support_flip"] = float(flip[corr].mean()) if corr.any() else np.nan
    m["support_flip_or_flag"] = float((flip | flag)[corr].mean()) if corr.any() else np.nan
    m["n_break"], m["n_preserve"], m["n_identity"] = int(sb.sum()), int(sp.sum()), int(si.sum())
    return m, credit


summary = {}
for name in args.variants:
    if not ckpt_path(cfg, name, seeds[0]).exists():
        print(f"skip {name}: no checkpoint")
        continue
    prev = VARIANTS[name]["factors"] == "prev"
    if VARIANTS[name]["factors"] == "oracle":
        print(f"skip {name}: benchmark factors are computed with the deployable (agnostic) detector")
        continue
    per_seed = {"nondeg": [], "unfiltered": []}
    for s in seeds:
        model = load_ckpt(cfg, vocab, name, s)
        P, sup_flag = {}, None
        for c in ["orig", "break", "preserve", "identity", "support"]:
            X = B[f"Xprev_{c}"] if prev else B[f"X_{c}"]
            o = predict_all(model, X)
            P[c] = o["logits"].argmax(1)
            if c == "support" and "support" in o:
                sup_flag = (o["support"].argmax(1) == 0) & obj_dep[P[c]]
        for subset in per_seed:
            m, credit = metrics_for(P, sup_flag, subset)
            per_seed[subset].append(m)
            if subset == "nondeg":
                np.savez_compressed(out_dir / f"{name}_s{s}.npz", credit=credit, chance=chance,
                                    break_set=sets["break"]["nondeg"], preserve_set=sets["preserve"]["nondeg"],
                                    preserve_ok=class_group[P["preserve"]] == own_group,
                                    **{f"pred_{k}": v for k, v in P.items()}, y=y)
    summary[name] = {}
    for subset, rows in per_seed.items():
        summary[name][subset] = {k: dict(mean=float(np.nanmean([r[k] for r in rows])),
                                         sd=float(np.nanstd([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0)
                                 for k in rows[0]}
    nd = summary[name]["nondeg"]
    print(f"[{name}] RRA_k {nd['rra_kappa']['mean']:.3f}±{nd['rra_kappa']['sd']:.3f}  break {nd['break']['mean']:.3f}  "
          f"artifact {nd['artifact']['mean']:.3f}  preserve {nd['preserve']['mean']:.3f}  FoM {nd['fom']['mean']:.3f}  "
          f"flip-or-flag {nd['support_flip_or_flag']['mean']:.3f}")
save_json(dict(seeds=seeds, n_eligible=int(len(y)), results=summary), res_dir(cfg) / "relshift.json")

"""Stage 75: paired statistics for the claimed comparisons.

Family (Holm-corrected): RRA_kappa for {typed vs flat_mlp, typed vs flat_linear,
flat_mlp vs flat_linear} x {datasets available}. Each comparison: exact McNemar on the
per-instance redirection credit (worst p over the five seeds), seed-averaged Delta RRA_kappa
with an instance-bootstrap 95% CI, and a bootstrap TOST equivalence test at ±margin.
Also: FoM(typed) - FoM(typed_noint) paired bootstrap CI, and IID McNemar typed vs flat_mlp.
-> results/stats.json
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.eval.metrics import fom, rra_kappa
from relcbm.eval.stats import bootstrap_ci, holm, mcnemar, tost_bootstrap
from relcbm.utils import base_parser, load_config, resolve, save_json, out_root

ap = base_parser(__doc__, dataset_required=False)
ap.add_argument("--datasets", nargs="+", default=["stanford40", "voc2012"])
ap.add_argument("--seeds", nargs="+", type=int, default=None)
args = ap.parse_args()
PAIRS = [("typed", "flat_mlp"), ("typed", "flat_linear"), ("flat_mlp", "flat_linear")]
out, pvals = {}, {}
for ds in args.datasets:
    cfg = load_config(f"configs/{ds}.yaml")
    rd = resolve(cfg["paths"]["results"]) / ds
    seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
    nb, margin = cfg["benchmark"]["n_boot"], cfg["benchmark"]["tost_margin"]

    def load(v):
        fs = [rd / "relshift" / f"{v}_s{s}.npz" for s in seeds]
        return [np.load(f) for f in fs] if all(f.exists() for f in fs) else None

    R = {v: load(v) for v in ["typed", "flat_mlp", "flat_linear", "typed_noint"]}
    if R["typed"] is None:
        print(f"skip {ds}: no relshift results")
        continue
    out[ds] = {}
    bs = R["typed"][0]["break_set"]
    chance = R["typed"][0]["chance"][bs]
    for a, b in PAIRS:
        if R[a] is None or R[b] is None:
            continue
        ca = np.stack([r["credit"][bs] for r in R[a]])     # seeds x n
        cb = np.stack([r["credit"][bs] for r in R[b]])
        ps = [mcnemar(x, z)["p"] for x, z in zip(ca, cb)]
        diff = lambda A, Bm, ch: np.mean([rra_kappa(x, ch) - rra_kappa(z, ch) for x, z in zip(A.T, Bm.T)])
        delta = diff(ca.T, cb.T, chance)
        ci = bootstrap_ci(diff, ca.T, cb.T, chance, n_boot=nb)
        tost = tost_bootstrap(diff, ca.T, cb.T, chance, margin=margin, n_boot=nb)
        key = f"{ds}:{a}_vs_{b}"
        pvals[key] = max(ps)
        out[ds][f"{a}_vs_{b}"] = dict(delta_rra=delta, ci95=ci, mcnemar_p_worst=max(ps), mcnemar_p_per_seed=ps,
                                      tost=tost, n=int(bs.sum()))
    # interaction term: FoM(typed) - FoM(typed_noint), resampling break and preserve sets independently
    if R["typed_noint"] is not None:
        ps_ = R["typed"][0]["preserve_set"]
        def fom_seedavg(Rv, ib, ip):
            return np.mean([fom(rra_kappa(r["credit"][bs][ib], chance[ib]), r["preserve_ok"][ps_][ip].mean())
                            for r in Rv])
        rng = np.random.RandomState(0)
        nbk, npr = int(bs.sum()), int(ps_.sum())
        base = fom_seedavg(R["typed"], np.arange(nbk), np.arange(npr)) - fom_seedavg(R["typed_noint"], np.arange(nbk), np.arange(npr))
        boots = []
        for _ in range(nb):
            ib, ip = rng.randint(0, nbk, nbk), rng.randint(0, npr, npr)
            boots.append(fom_seedavg(R["typed"], ib, ip) - fom_seedavg(R["typed_noint"], ib, ip))
        out[ds]["fom_delta_interaction"] = dict(delta=float(base), ci95=[float(np.percentile(boots, 2.5)),
                                                                         float(np.percentile(boots, 97.5))])
    # IID McNemar typed vs flat_mlp (worst of seeds)
    ck = rd / "checkpoints"
    if all((ck / f"{v}_s{s}_test.npz").exists() for v in ["typed", "flat_mlp"] for s in seeds):
        ps = []
        for s in seeds:
            ta, tb = np.load(ck / f"typed_s{s}_test.npz"), np.load(ck / f"flat_mlp_s{s}_test.npz")
            ps.append(mcnemar(ta["logits"].argmax(1) == ta["y"], tb["logits"].argmax(1) == tb["y"])["p"])
        out[ds]["iid_typed_vs_flat_mlp"] = dict(mcnemar_p_worst=max(ps), per_seed=ps)

adj = holm(pvals)
for key, p in adj.items():
    ds, comp = key.split(":")
    out[ds][comp]["holm_p"] = p
out["family"] = dict(size=len(pvals), members=list(pvals))
save_json(out, out_root("results") / "stats.json")
print({k: round(v, 4) for k, v in adj.items()})

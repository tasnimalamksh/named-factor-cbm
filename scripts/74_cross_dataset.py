"""Stage 74: cross-dataset reuse in the shared named factor space.

The 227 factors are dataset-agnostic, so a head trained on one dataset can be applied to
the other's factors directly. Accuracy is measured on the target dataset's TEST instances of
the shared action classes (predictions restricted to the shared classes).
-> results/cross_dataset.json   (needs both datasets processed and `typed` trained)
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import FactorData, ckpt_path, load_ckpt
from relcbm.models.train import predict
from relcbm.utils import base_parser, load_config, resolve, save_json

# Stanford-40 class -> VOC-2012 class
S2V = {"jumping": "jumping", "phoning": "phoning", "playing_guitar": "playinginstrument",
       "playing_violin": "playinginstrument", "reading": "reading", "riding_a_bike": "ridingbike",
       "riding_a_horse": "ridinghorse", "running": "running", "taking_photos": "takingphoto",
       "using_a_computer": "usingcomputer", "walking_the_dog": "walking"}

ap = base_parser(__doc__, dataset_required=False)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
args = ap.parse_args()
cs, cv = load_config("configs/stanford40.yaml"), load_config("configs/voc2012.yaml")
seeds = args.seeds if args.seeds is not None else cs["train"]["seeds"]
Ds, Dv = FactorData(cs), FactorData(cv)
Sc, Vc = Ds.vocab.classes, Dv.vocab.classes
out = {}

# VOC -> Stanford: VOC head on Stanford test instances of mapped classes
te = Ds.idx["test"]
ys = np.array([Vc.index(S2V[Sc[l]]) if Sc[l] in S2V else -1 for l in Ds.y[te]])
keep = ys >= 0
accs = []
for s in seeds:
    if not ckpt_path(cv, "typed", s).exists():
        break
    m = load_ckpt(cv, Dv.vocab, "typed", s)
    accs.append(float((predict(m, Ds.X["agnostic"][te][keep]).argmax(1) == ys[keep]).mean()))
out["voc_to_stanford"] = dict(acc=float(np.mean(accs)) if accs else None, n=int(keep.sum()), per_seed=accs)

# Stanford -> VOC: Stanford head restricted to the mapped classes, prediction mapped to VOC
te = Dv.idx["test"]
cols = [Sc.index(c) for c in S2V]
to_v = np.array([Vc.index(S2V[c]) for c in S2V])
yv = Dv.y[te]
keep = np.isin(yv, to_v)
accs = []
for s in seeds:
    if not ckpt_path(cs, "typed", s).exists():
        break
    m = load_ckpt(cs, Ds.vocab, "typed", s)
    L = predict(m, Dv.X["agnostic"][te][keep])[:, cols]
    accs.append(float((to_v[L.argmax(1)] == yv[keep]).mean()))
out["stanford_to_voc"] = dict(acc=float(np.mean(accs)) if accs else None, n=int(keep.sum()), per_seed=accs)
save_json(dict(mapping=S2V, results=out), resolve(cs["paths"]["results"]) / "cross_dataset.json")
print(out)

"""Stage 73: error decomposition and detection coverage for the typed head.

Each test error of the deployable (agnostic-detector) model is assigned to exactly one of:
  fixed_by_oracle_object - correct when the oracle (class-conditioned) object crop is used
  pose_failure           - not fixed by the oracle object and pose_valid == False
  persists               - wrong even with the oracle object crop and valid keypoints
Coverage: test accuracy with vs without a detected object.  -> results/<ds>/error_analysis.json
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import FactorData, load_ckpt
from relcbm.models.train import predict
from relcbm.utils import base_parser, cfg_from_args, res_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
args = ap.parse_args()
cfg = cfg_from_args(args)
D = FactorData(cfg)
seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
te = D.idx["test"]
y = D.y[te]
Xa, Xo = D.X["agnostic"][te], D.X["oracle"][te]
pv = D.pose_valid[te]
ov = D.obj_valid["agnostic"][te]

rows = []
for s in seeds:
    m = load_ckpt(cfg, D.vocab, "typed", s)
    pa, po = predict(m, Xa).argmax(1), predict(m, Xo).argmax(1)
    err = pa != y
    fixed = err & (po == y)
    pose_f = err & ~fixed & ~pv
    persist = err & ~fixed & pv
    n = max(err.sum(), 1)
    rows.append(dict(seed=s, n_errors=int(err.sum()), fixed_by_oracle_object=float(fixed.sum() / n),
                     pose_failure=float(pose_f.sum() / n), persists=float(persist.sum() / n),
                     acc_with_object=float((pa == y)[ov].mean()) if ov.any() else np.nan,
                     acc_without_object=float((pa == y)[~ov].mean()) if (~ov).any() else np.nan,
                     oracle_acc=float((po == y).mean())))
keys = [k for k in rows[0] if k != "seed"]
summary = {k: float(np.nanmean([r[k] for r in rows])) for k in keys}
summary["test_frac_without_object"] = float((~ov).mean())
summary["test_frac_pose_invalid"] = float((~pv).mean())
save_json(dict(summary=summary, per_seed=rows), res_dir(cfg) / "error_analysis.json")
print(summary)

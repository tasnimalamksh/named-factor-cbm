"""Stage 50: train + evaluate heads (5 seeds) on cached factors.

  python scripts/50_train.py --dataset stanford40 --variants main            # typed, flat_mlp, flat_linear
  python scripts/50_train.py --dataset stanford40 --variants all --seeds 0 1 2
  python scripts/50_train.py --dataset stanford40 --variants typed --overfit 500   # sanity check

Per variant -> results/<ds>/train/<variant>.json (per-seed IID accuracy, macro-mAP,
contradictory-scene accuracy, scene-neutralised accuracy, training curves, #params) and
checkpoints + test logits under results/<ds>/checkpoints/.
"""
import _bootstrap  # noqa: F401

import numpy as np

from relcbm.data.cache import FactorData, save_ckpt
from relcbm.eval.metrics import accuracy, macro_map
from relcbm.models.heads import n_params
from relcbm.models.train import predict, predict_all, train_head
from relcbm.models.variants import ABLATIONS, MAIN, VARIANTS
from relcbm.utils import base_parser, cfg_from_args, res_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--variants", nargs="+", default=["main"])
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--overfit", type=int, default=0, help="overfit sanity check on N training instances")
args = ap.parse_args()
cfg = cfg_from_args(args)
D = FactorData(cfg)
seeds = args.seeds if args.seeds is not None else cfg["train"]["seeds"]
names = []
for v in args.variants:
    names += MAIN if v == "main" else (MAIN + ABLATIONS if v == "all" else [v])
out_dir = res_dir(cfg) / "train"


def contradictory_perm(y, seed=12345):
    """For each test instance pick a donor scene from a DIFFERENT-class test instance (fixed)."""
    rng = np.random.RandomState(seed)
    perm = np.zeros(len(y), int)
    for i in range(len(y)):
        cand = np.where(y != y[i])[0]
        perm[i] = cand[rng.randint(len(cand))]
    return perm


if args.overfit:
    Xtr, ytr = D.get("typed", "train")
    n = min(args.overfit, len(ytr))
    cfg["train"]["patience"] = 10 ** 9
    cfg["train"]["epochs"] = 300
    m, hist, info = train_head("typed", D.vocab, cfg, Xtr[:n], ytr[:n], Xtr[:n], ytr[:n], seed=0,
                               obj_valid_tr=D.obj_valid["agnostic"][D.idx["train"]][:n])
    acc = accuracy(predict(m, Xtr[:n]), ytr[:n])
    save_json(dict(n=n, train_acc=acc, epochs=len(hist)), out_dir / "overfit_sanity.json")
    print(f"overfit sanity: train acc on {n} instances = {acc:.3f}")
    raise SystemExit

for name in names:
    mode = D.mode(name)
    Xtr, ytr = D.get(name, "train")
    Xva, yva = D.get(name, "val")
    Xte, yte = D.get(name, "test")
    ssl = D.scene_slice(name)
    perm = contradictory_perm(yte)
    Xcon = Xte.copy()
    Xcon[:, ssl] = Xte[perm][:, ssl]
    Xneu = Xte.copy()
    Xneu[:, ssl] = Xtr[:, ssl].mean(0)
    per_seed = []
    for s in seeds:
        m, hist, info = train_head(name, D.vocab, cfg, Xtr, ytr, Xva, yva, seed=s,
                                   obj_valid_tr=D.obj_valid[mode][D.idx["train"]], scene_sl=ssl,
                                   prev_split=D.prev_split if mode == "prev" else None)
        save_ckpt(m, cfg, name, s, Xtr.shape[1], D.prev_split if mode == "prev" else None)
        out = predict_all(m, Xte)
        lc, ln = predict(m, Xcon), predict(m, Xneu)
        np.savez_compressed(res_dir(cfg) / "checkpoints" / f"{name}_s{s}_test.npz", logits=out["logits"],
                            logits_contra=lc, gamma=out.get("gamma", np.zeros(0)), y=yte,
                            support=out.get("support", np.zeros(0)), logits_val=predict(m, Xva), y_val=yva,
                            obj_valid=D.obj_valid[mode][D.idx["test"]])
        rec = dict(seed=s, iid_acc=accuracy(out["logits"], yte), iid_map=macro_map(out["logits"], yte),
                   contra_acc=accuracy(lc, yte), neutral_acc=accuracy(ln, yte),
                   val_acc=hist[info["best_epoch"]]["val_acc"], train_acc=hist[info["best_epoch"]]["train_acc"],
                   history=hist, **info)
        if "gamma" in out:
            rec["gamma_mean"] = float(out["gamma"].mean())
            rec["gamma_mean_contra"] = float(predict(m, Xcon, key="gamma").mean())
        per_seed.append(rec)
        print(f"[{name} s{s}] iid {rec['iid_acc']:.3f} mAP {rec['iid_map']:.3f} contra {rec['contra_acc']:.3f} "
              f"val {rec['val_acc']:.3f} epochs {info['epochs_run']}", flush=True)

    def ms(k):
        v = np.array([r[k] for r in per_seed], float)
        return dict(mean=float(v.mean()), sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0)

    summary = dict(variant=name, config=VARIANTS[name], n_params=n_params(m), seeds=seeds,
                   n_train=len(ytr), n_val=len(yva), n_test=len(yte),
                   iid_acc=ms("iid_acc"), iid_map=ms("iid_map"), contra_acc=ms("contra_acc"),
                   neutral_acc=ms("neutral_acc"), val_acc=ms("val_acc"), train_acc=ms("train_acc"),
                   per_seed=per_seed)
    save_json(summary, out_dir / f"{name}.json")

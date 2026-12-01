"""Stage 40: compute the named factor matrices from the cached perception outputs.
-> factors.npz with X_agnostic (deployable), X_oracle (oracle object query), X_prev (two-branch
CBM baseline features), validity flags, labels and splits."""
import _bootstrap  # noqa: F401

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from relcbm.factors.build import object_factors, phrase_scores, pose_factors, predicate_params, relation_factors
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, save_json

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
fd = feat_dir(cfg)
out = fd / "factors.npz"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit
vocab = Vocab(cfg)
pc = cfg["perception"]
scale = cfg["factors"]["clip_logit_scale"]
df = pd.read_parquet(fd / "index.parquet")
if args.limit:
    df = df.head(args.limit)
pose = np.load(fd / "pose.npz", allow_pickle=True)
obj = np.load(fd / "objects.npz", allow_pickle=True)
clip = np.load(fd / "clip.npz", allow_pickle=True)
for name, a in [("pose", pose), ("objects", obj), ("clip", clip)]:
    assert (a["inst_id"] == df.inst_id.to_numpy()).all(), f"{name} not aligned with index"

pp, rp = predicate_params(cfg)
P, P_valid = pose_factors(pose["kpts_norm"], pp, pc["kpt_conf"])
pboxes = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
f32 = lambda k: clip[k].astype(np.float32)

X = {}
for m, name in [("agn", "agnostic"), ("orc", "oracle")]:
    masks = []
    for i, iid in enumerate(tqdm(df.inst_id, desc=f"relations[{m}]")):
        if obj[f"{m}_valid"][i]:
            mk = cv2.imread(str(fd / "masks" / m / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
            masks.append(mk > 0 if mk is not None else None)
        else:
            masks.append(None)
    R = relation_factors(pose["kpts_norm"], pboxes, obj[f"{m}_box"], masks, obj[f"{m}_valid"], rp, pc["kpt_conf"])
    O = object_factors(f32(f"emb_obj_{m}"), clip["text_cat"], clip["text_aff"], obj[f"{m}_valid"], scale)
    S = phrase_scores(f32("emb_scene"), clip["text_scene"], None, scale)
    X[name] = np.concatenate([P, R, O, S], 1)
    assert X[name].shape[1] == vocab.n_factors

# previous-paper style two-branch CBM features: [person-crop concepts | full-image context]
A = phrase_scores(f32("emb_person"), np.concatenate([clip["text_action"], clip["text_cat"]]), None, scale)
Sf = phrase_scores(f32("emb_full"), clip["text_scene"], None, scale)
X_prev = np.concatenate([A, Sf], 1)

np.savez_compressed(out, inst_id=df.inst_id.to_numpy(), X_agnostic=X["agnostic"], X_oracle=X["oracle"],
                    X_prev=X_prev, prev_split=A.shape[1], pose_valid=pose["pose_valid"],
                    pose_pred_valid=P_valid, obj_valid_agn=obj["agn_valid"], obj_valid_orc=obj["orc_valid"],
                    label=df.label.to_numpy(), split=df.split.to_numpy(), factor_names=np.array(vocab.factor_names))
counts = {k: s.stop - s.start for k, s in vocab.slices.items()}
save_json(dict(n=len(df), factor_counts=counts, total=vocab.n_factors,
               pose_predicate_valid_rate=float(P_valid.mean())), fd / "factors_info.json")
print(counts, "total", vocab.n_factors)

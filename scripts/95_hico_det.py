"""Stage 95: external validity on HICO-DET (known-box setting).

Input: HICO-DET images + annotations in the widely used QPIC/CDN JSON format
  [{"file_name": "...jpg",
    "annotations": [{"bbox": [x1,y1,x2,y2], "category_id": <COCO id>}, ...],
    "hoi_annotation": [{"subject_id": i, "object_id": j, "category_id": <verb id>,
                        "hoi_category_id": <1..600>}, ...]}, ...]
Each (subject, object) pair is one instance with a multi-label set of HOI classes.

Per pair: pose predicates (YOLO matched to the GT person box), relation predicates (SAM-2
mask of the GT object box) and object factors (CLIP on the GT object crop) = 11+13+63 = 87
factors (scene omitted). A linear multi-label read-out over all HOI classes is trained on
train; known-object evaluation scores only HOIs whose object matches the GT object class.
Reported: mAP Full / Rare (<10 train instances) / Non-Rare, rare retention = Rare/Non-Rare,
the same for a pose+relation-only read-out (24 factors), category-bootstrap CIs, and the
zero-shot ROC-AUC of the object-category factors for their COCO objects.

  python scripts/95_hico_det.py --hico-root /data/hico_20160224_det \
      --train-json annotations/trainval_hico.json --test-json annotations/test_hico.json
  python scripts/95_hico_det.py --selftest      # mock annotation built from Stanford-40 (code-path check)
-> results/hico_det.json   (results/hico_det_selftest.json for --selftest)
"""
import _bootstrap  # noqa: F401

import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

from relcbm.factors.build import object_factors, predicate_params, relation_factors
from relcbm.factors.pose_predicates import batch_pose_predicates
from relcbm.perception.clip_encoder import CLIPEncoder
from relcbm.perception.geometry import crop
from relcbm.perception.objects import SAM2Segmenter
from relcbm.perception.pose import PoseEstimator, match_to_gt, normalize_keypoints
from relcbm.utils import Vocab, base_parser, load_config, resolve, save_json, set_seed, out_root

# our object-bank categories -> COCO category ids (for the zero-shot object AUC)
CAT2COCO = {"horse": [19], "bicycle": [2], "motorbike": [4], "boat": [9], "car": [3], "mobile phone": [77],
            "cup": [47], "bottle": [44], "wine glass": [46], "book": [84], "frisbee": [34], "ball": [37],
            "toothbrush": [90], "laptop": [73], "television": [72], "dog": [18], "umbrella": [28], "knife": [49],
            "sink": [81], "fruit": [52, 53, 55], "vegetables": [56, 57]}

ap = base_parser(__doc__, dataset_required=False)
ap.add_argument("--hico-root", default=None)
ap.add_argument("--train-json", default="annotations/trainval_hico.json")
ap.add_argument("--test-json", default="annotations/test_hico.json")
ap.add_argument("--train-images", default="images/train2015")
ap.add_argument("--test-images", default="images/test2015")
ap.add_argument("--selftest", action="store_true")
ap.add_argument("--rare-threshold", type=int, default=10)
ap.add_argument("--factors-only", choices=["train", "test"], default=None,
                help="only compute and cache this split's factors, then exit")
args = ap.parse_args()
cfg = load_config("configs/stanford40.yaml")      # shared perception / factor settings
V = Vocab(cfg)
pc = cfg["perception"]
tag = "hico_det_selftest" if args.selftest else "hico_det"
fd = out_root("features") / tag
fd.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ annotations -> pair table
def mock_from_stanford():
    """A HICO-format annotation built from the processed Stanford-40 subset (code-path check)."""
    sf = out_root("features") / "stanford40"
    df = pd.read_parquet(sf / "index.parquet")
    ob = np.load(sf / "objects.npz", allow_pickle=True)
    out = {"train": [], "test": []}
    for i, r in enumerate(df.itertuples()):
        if not ob["agn_valid"][i]:
            continue
        cat = V.categories[int(ob["agn_cat"][i])]
        coco = CAT2COCO.get(cat, [1])[0]
        rec = dict(file_name=r.image, annotations=[dict(bbox=[r.x1, r.y1, r.x2, r.y2], category_id=1),
                                                   dict(bbox=ob["agn_box"][i].tolist(), category_id=coco)],
                   hoi_annotation=[dict(subject_id=0, object_id=1, category_id=int(r.label) + 1,
                                        hoi_category_id=None)])
        out["test" if r.split == "test" else "train"].append(rec)
    return out


def pairs_from(anns, img_dir):
    rows = []
    for a in anns:
        path = a["file_name"] if Path(a["file_name"]).is_absolute() else str(Path(img_dir) / a["file_name"])
        groups = {}
        for h in a["hoi_annotation"]:
            key = (h["subject_id"], h["object_id"])
            # HOI class = (verb id, object COCO id). QPIC's trainval JSON carries hoi_category_id but
            # its test JSON does not, so always key on the pair to get one consistent 600-class space.
            hid = f"{h['category_id']}_{a['annotations'][h['object_id']]['category_id']}"
            groups.setdefault(key, set()).add(hid)
        for (s, o), hs in groups.items():
            rows.append(dict(image=path, pbox=a["annotations"][s]["bbox"], obox=a["annotations"][o]["bbox"],
                             obj_coco=a["annotations"][o]["category_id"], hois=sorted(hs, key=str)))
    return rows


if args.selftest:
    m = mock_from_stanford()
    P = {"train": pairs_from(m["train"], ""), "test": pairs_from(m["test"], "")}
else:
    root = Path(args.hico_root)
    P = {"train": pairs_from(json.load(open(root / args.train_json)), root / args.train_images),
         "test": pairs_from(json.load(open(root / args.test_json)), root / args.test_images)}
if args.limit:
    P = {k: v[: args.limit] for k, v in P.items()}
print({k: len(v) for k, v in P.items()})


# ------------------------------------------------------------------ perception -> 87 factors (cached)
def factors(split, rows):
    cache = fd / f"{split}_factors.npz"
    if cache.exists() and not args.force:
        return np.load(cache)["X"]
    pose = PoseEstimator(cfg["models"]["pose"], cfg["models"]["pose_fallback"], device=args.device)
    sam = SAM2Segmenter(cfg["models"]["segmenter"], device=args.device)
    enc = CLIPEncoder(cfg["models"]["clip"], device=args.device)
    tc, ta = enc.texts(V.category_phrases), enc.texts(V.affordance_phrases)
    _, rel_params = predicate_params(cfg)
    by_img = {}
    for k, r in enumerate(rows):
        by_img.setdefault(r["image"], []).append(k)
    N = len(rows)
    kpn = np.zeros((N, 17, 3), np.float32)
    masks, crops = [None] * N, [None] * N
    imgs = sorted(by_img)
    for img_path, (b, kk) in tqdm(zip(imgs, pose.detect(imgs)), total=len(imgs), desc=f"hico {split}"):
        image = Image.open(img_path).convert("RGB")
        arr = np.array(image)
        ks = by_img[img_path]
        ms = sam(image, [rows[k]["obox"] for k in ks])
        for k, mk in zip(ks, ms):
            kp, _, _ = match_to_gt(rows[k]["pbox"], b, kk, pc["pose_match_iou"])
            kpn[k] = normalize_keypoints(kp[None], np.array([rows[k]["pbox"]], np.float32))[0]
            masks[k] = mk
            crops[k] = crop(arr, rows[k]["obox"], pc["crop_pad"])
    Pp, _ = batch_pose_predicates(kpn)
    R = relation_factors(kpn, [r["pbox"] for r in rows], [r["obox"] for r in rows], masks, np.ones(N, bool),
                         rel_params, pc["kpt_conf"])
    E = enc.images(crops)
    O = object_factors(E, tc, ta, np.ones(N, bool), cfg["factors"]["clip_logit_scale"])
    X = np.concatenate([Pp, R, O], 1).astype(np.float32)
    np.savez_compressed(cache, X=X)
    return X


if args.factors_only:                      # cache one split's factors (e.g. on a second GPU) and stop
    factors(args.factors_only, P[args.factors_only])
    raise SystemExit(0)
Xtr, Xte = factors("train", P["train"]), factors("test", P["test"])
hois = sorted({h for r in P["train"] + P["test"] for h in r["hois"]}, key=str)
hidx = {h: i for i, h in enumerate(hois)}
H = len(hois)


def Y(rows):
    y = np.zeros((len(rows), H), np.float32)
    for i, r in enumerate(rows):
        y[i, [hidx[h] for h in r["hois"]]] = 1
    return y


Ytr, Yte = Y(P["train"]), Y(P["test"])
# HOI -> object (known-object evaluation mask)
hoi_obj = {}
for r in P["train"] + P["test"]:
    for h in r["hois"]:
        hoi_obj[hidx[h]] = r["obj_coco"]
allowed = np.array([[hoi_obj[j] == r["obj_coco"] for j in range(H)] for r in P["test"]])
n_train = Ytr.sum(0)
rare = n_train < args.rare_threshold


def train_linear(Xa, Ya, seed=0, epochs=200):
    set_seed(seed)
    rng = np.random.RandomState(seed)
    va = rng.rand(len(Xa)) < 0.1
    mu, sd = Xa[~va].mean(0), Xa[~va].std(0) + 1e-6
    lin = torch.nn.Linear(Xa.shape[1], H)
    opt = torch.optim.AdamW(lin.parameters(), lr=1e-2, weight_decay=1e-4)
    xt, yt = torch.tensor((Xa[~va] - mu) / sd), torch.tensor(Ya[~va])
    xv, yv = torch.tensor((Xa[va] - mu) / sd), torch.tensor(Ya[va])
    best, state, wait = 1e9, None, 0
    for _ in range(epochs):
        for idx in torch.randperm(len(xt)).split(1024):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(lin(xt[idx]), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            vl = float(torch.nn.functional.binary_cross_entropy_with_logits(lin(xv), yv)) if va.any() else float(loss)
        if vl < best - 1e-5:
            best, state, wait = vl, {k: v.clone() for k, v in lin.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 15:
                break
    lin.load_state_dict(state)
    return lambda X: lin(torch.tensor((X - mu) / sd)).detach().numpy()


def per_class_ap(S):
    S = np.where(allowed, S, -1e9)
    ap = np.full(H, np.nan)
    for j in range(H):
        if Yte[:, j].any():
            ap[j] = average_precision_score(Yte[:, j], S[:, j])
    return ap


def summarize(ap, prefix=""):
    ok = ~np.isnan(ap)
    rng = np.random.RandomState(0)
    out = {}
    for name, sel in [("full", ok), ("rare", ok & rare), ("nonrare", ok & ~rare)]:
        a = ap[sel]
        out[prefix + name] = float(a.mean()) if len(a) else None
        if len(a):
            bs = [a[rng.randint(0, len(a), len(a))].mean() for _ in range(1000)]
            out[prefix + name + "_ci"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if out.get(prefix + "rare") is not None and out.get(prefix + "nonrare"):
        out[prefix + "retention"] = out[prefix + "rare"] / out[prefix + "nonrare"]
    return out


res = dict(n_train_pairs=len(Xtr), n_test_pairs=len(Xte), n_hoi=H, n_rare=int(rare.sum()), selftest=args.selftest)
res.update(summarize(per_class_ap(train_linear(Xtr, Ytr)(Xte))))
pr = slice(0, 24)                                       # pose (11) + relation (13)
res.update(summarize(per_class_ap(train_linear(Xtr[:, pr], Ytr)(Xte[:, pr])), "poserel_"))
aucs = {}
coco_te = np.array([r["obj_coco"] for r in P["test"]])
for cat, ids in CAT2COCO.items():
    pos = np.isin(coco_te, ids)
    if 0 < pos.sum() < len(pos):
        aucs[cat] = float(roc_auc_score(pos, Xte[:, V.cat_factor_index(cat)]))
res["obj_auc_per_category"] = aucs
res["obj_auc"] = float(np.mean(list(aucs.values()))) if aucs else None
save_json(res, out_root("results") / f"{tag}.json")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items() if not k.endswith("_ci") and k != "obj_auc_per_category"})

"""Stage 60: object asset bank for the relational-shift benchmark, from TRAINING images only
(a held-out donor pool; test images are never donors). Oracle-query detection box -> SAM-2
mask -> QC (relative area, solidity, CLIP category rank, min size) -> RGBA PNG + metadata."""
import _bootstrap  # noqa: F401

from collections import Counter

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, save_json

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
vocab = Vocab(cfg)
fd = feat_dir(cfg)
bc = cfg["benchmark"]
out = fd / "assets"
if (out / "assets.json").exists() and not args.force:
    print("assets exist (use --force)")
    raise SystemExit
df = pd.read_parquet(fd / "index.parquet")
obj = np.load(fd / "objects.npz", allow_pickle=True)
clip = np.load(fd / "clip.npz", allow_pickle=True)
cat_scores = clip["emb_obj_orc"].astype(np.float32) @ clip["text_cat"].astype(np.float32).T

records, reasons = [], Counter()
for i, r in enumerate(df.itertuples()):
    if r.split != "train" or not obj["orc_valid"][i]:
        continue
    cat = vocab.categories[int(obj["orc_cat"][i])]
    m = cv2.imread(str(fd / "masks" / "orc" / f"{r.inst_id}.png"), cv2.IMREAD_GRAYSCALE)
    if m is None:
        continue
    m = m > 0
    area = m.mean()
    if not (bc["asset_area_range"][0] <= area <= bc["asset_area_range"][1]):
        reasons["area"] += 1
        continue
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    big = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(big))
    solidity = cv2.contourArea(big) / max(hull, 1e-6)
    if solidity < bc["asset_min_solidity"]:
        reasons["solidity"] += 1
        continue
    rank = int((cat_scores[i] > cat_scores[i, vocab.categories.index(cat)]).sum())
    if rank >= bc["asset_clip_topk"]:
        reasons["clip"] += 1
        continue
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    if min(y1 - y0, x1 - x0) < bc["asset_min_side_px"]:
        reasons["size"] += 1
        continue
    img = np.array(Image.open(r.image).convert("RGB"))
    rgba = np.dstack([img[y0:y1, x0:x1], (m[y0:y1, x0:x1] * 255).astype(np.uint8)])
    (out / cat).mkdir(parents=True, exist_ok=True)
    path = out / cat / f"{r.inst_id}.png"
    cv2.imwrite(str(path), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
    records.append(dict(category=cat, group=vocab.cat2group[cat], source=r.inst_id, path=str(path.relative_to(fd)),
                        area=float(area), solidity=float(solidity), clip_rank=rank))

counts = Counter(r["category"] for r in records)
save_json(dict(assets=records, counts=dict(counts), rejected=dict(reasons)), out / "assets.json")
print("assets per category:", dict(counts))
print("rejected:", dict(reasons))

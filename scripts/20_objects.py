"""Stage 20: interacting-object localisation (OWLv2, class-agnostic + oracle-query) and
SAM-2 masks for persons and objects. -> objects.npz, masks/{person,agn,orc}/<inst_id>.png"""
import _bootstrap  # noqa: F401

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from relcbm.perception.objects import OWLv2, SAM2Segmenter, select_object
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, save_json, timed

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
fd = feat_dir(cfg)
out = fd / "objects.npz"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit
vocab = Vocab(cfg)
pc = cfg["perception"]
df = pd.read_parquet(fd / "index.parquet")
if args.limit:
    df = df.head(args.limit)
for k in ["person", "agn", "orc"]:
    (fd / "masks" / k).mkdir(parents=True, exist_ok=True)

queries = [pc["owl_text_template"].format(p) for p in vocab.category_phrases]
all_q = np.arange(len(queries))
class_q = {c: np.array([vocab.categories.index(o) for o in objs], int) for c, objs in vocab.class_objects.items()}

N = len(df)
res = {m: dict(box=np.zeros((N, 4), np.float32), score=np.zeros(N, np.float32),
               cat=np.full(N, -1, np.int32), valid=np.zeros(N, bool)) for m in ["agn", "orc"]}

with timed("objects"):
    owl = OWLv2(cfg["models"]["detector"], queries, device=args.device)
    sam = SAM2Segmenter(cfg["models"]["segmenter"], device=args.device)
    for img_path, g in tqdm(df.groupby("image", sort=True), desc="owlv2+sam2"):
        image = Image.open(img_path).convert("RGB")
        boxes, scores = owl(image)
        prompts, keys = [], []
        for i, r in zip(g.index, g.itertuples()):
            pbox = [r.x1, r.y1, r.x2, r.y2]
            prompts.append(pbox)
            keys.append(("person", r.inst_id))
            for m, qidx, thr in [("agn", all_q, pc["det_score_agnostic"]), ("orc", class_q[r.cls], pc["det_score_oracle"])]:
                sel = select_object(pbox, boxes, scores, qidx, thr, pc["det_center_dist_H"], pc["det_max_person_iou"])
                if sel is not None:
                    res[m]["box"][i], res[m]["score"][i], res[m]["cat"][i] = sel
                    res[m]["valid"][i] = True
                    prompts.append(sel[0].tolist())
                    keys.append((m, r.inst_id))
        masks = sam(image, prompts)
        for (kind, iid), msk in zip(keys, masks):
            cv2.imwrite(str(fd / "masks" / kind / f"{iid}.png"), msk.astype(np.uint8) * 255)

np.savez_compressed(out, inst_id=df.inst_id.to_numpy(),
                    **{f"{m}_{k}": v for m, d in res.items() for k, v in d.items()})
dep = df.cls.isin(vocab.object_dependent).to_numpy()
stats = dict(n=N, sam2=sam.ok,
             agn_valid_rate=float(res["agn"]["valid"].mean()),
             orc_valid_rate_object_classes=float(res["orc"]["valid"][dep].mean()) if dep.any() else None,
             agn_valid_rate_object_classes=float(res["agn"]["valid"][dep].mean()) if dep.any() else None,
             agn_matches_class_object=float(np.mean([
                 res["agn"]["cat"][i] in class_q[c] for i, c in enumerate(df.cls) if dep[i] and res["agn"]["valid"][i]
             ])) if dep.any() else None)
save_json(stats, fd / "objects_stats.json")
print(stats)

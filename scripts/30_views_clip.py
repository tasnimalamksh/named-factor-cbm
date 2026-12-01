"""Stage 30: build views and their CLIP ViT-L/14 embeddings.

views: full | person_crop | object_crop (agnostic) | object_crop (oracle) | scene_only
(scene_only = person + agnostic object removed by inpainting, grey-fill fallback).
Also caches the text embeddings of every concept bank. -> clip.npz
"""
import _bootstrap  # noqa: F401

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from relcbm.perception.clip_encoder import CLIPEncoder
from relcbm.perception.geometry import crop
from relcbm.perception.views import remove_regions
from relcbm.utils import Vocab, base_parser, cfg_from_args, debug_dir, feat_dir, save_json, timed

ap = base_parser(__doc__)
ap.add_argument("--chunk", type=int, default=256)
args = ap.parse_args()
cfg = cfg_from_args(args)
fd = feat_dir(cfg)
out = fd / "clip.npz"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit
vocab = Vocab(cfg)
pc = cfg["perception"]
df = pd.read_parquet(fd / "index.parquet")
if args.limit:
    df = df.head(args.limit)
obj = np.load(fd / "objects.npz", allow_pickle=True)
assert (obj["inst_id"] == df.inst_id.to_numpy()).all(), "objects.npz not aligned with index"


def read_mask(kind, iid, shape):
    m = cv2.imread(str(fd / "masks" / kind / f"{iid}.png"), cv2.IMREAD_GRAYSCALE)
    return np.zeros(shape, bool) if m is None else m > 0


enc = CLIPEncoder(cfg["models"]["clip"], device=args.device)
N = len(df)
D = enc.model.config.projection_dim
E = {k: np.zeros((N, D), np.float16) for k in ["full", "person", "obj_agn", "obj_orc", "scene"]}
dbg = debug_dir(cfg) / f"scene_only_{cfg['dataset']}"
dbg.mkdir(parents=True, exist_ok=True)

with timed("views+clip"):
    for s in tqdm(range(0, N, args.chunk), desc="clip chunks"):
        part = df.iloc[s:s + args.chunk]
        views = {k: [] for k in E}
        idx = {k: [] for k in E}
        for i, r in zip(part.index, part.itertuples()):
            img = np.array(Image.open(r.image).convert("RGB"))
            pbox = [r.x1, r.y1, r.x2, r.y2]
            views["full"].append(img); idx["full"].append(i)
            views["person"].append(crop(img, pbox, pc["crop_pad"])); idx["person"].append(i)
            for m in ["agn", "orc"]:
                if obj[f"{m}_valid"][i]:
                    views[f"obj_{m}"].append(crop(img, obj[f"{m}_box"][i], pc["crop_pad"])); idx[f"obj_{m}"].append(i)
            rm = read_mask("person", r.inst_id, img.shape[:2])
            if obj["agn_valid"][i]:
                rm |= read_mask("agn", r.inst_id, img.shape[:2])
            sc = remove_regions(img, rm, pc["scene_fill"], pc["mask_dilate_px"], pc["inpaint_max_side"])
            views["scene"].append(sc); idx["scene"].append(i)
            if i < 12:
                cv2.imwrite(str(dbg / f"{r.inst_id}.jpg"), cv2.cvtColor(np.concatenate([img, sc], 1), cv2.COLOR_RGB2BGR))
        for k in E:
            if views[k]:
                E[k][idx[k]] = enc.images(views[k], pc["clip_batch"]).astype(np.float16)

text = dict(text_cat=enc.texts(vocab.category_phrases), text_aff=enc.texts(vocab.affordance_phrases),
            text_scene=enc.texts(vocab.scene_phrases), text_action=enc.texts(vocab.action_phrases))
np.savez_compressed(out, inst_id=df.inst_id.to_numpy(), logit_scale=enc.logit_scale,
                    **{f"emb_{k}": v for k, v in E.items()}, **text)
save_json(dict(n=N, dim=D, scene_fill=pc["scene_fill"], logit_scale=enc.logit_scale), fd / "clip_info.json")
print("saved", out)

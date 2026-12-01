"""Stage 90: end-to-end inference cost per image (latency + GFLOPs) on real test images.

Stages timed: YOLO11x-pose, OWLv2 detection, SAM-2 (person + object), scene-view inpainting
and CLIP (object crop + scene view), factor computation and the trained head.
-> results/system_cost.json
"""
import _bootstrap  # noqa: F401

import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.flop_counter import FlopCounterMode

from relcbm.data.cache import load_ckpt
from relcbm.factors.build import object_factors, phrase_scores, relation_factors
from relcbm.factors.pose_predicates import batch_pose_predicates
from relcbm.perception.clip_encoder import CLIPEncoder
from relcbm.perception.geometry import crop
from relcbm.perception.objects import OWLv2, SAM2Segmenter, select_object
from relcbm.perception.pose import PoseEstimator, match_to_gt, normalize_keypoints
from relcbm.perception.views import remove_regions
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, resolve, save_json

ap = base_parser(__doc__)
ap.add_argument("--n-images", type=int, default=30)
args = ap.parse_args()
cfg = cfg_from_args(args)
V = Vocab(cfg)
pc = cfg["perception"]
dev = args.device
df = pd.read_parquet(feat_dir(cfg) / "index.parquet")
rows = df[df.split == "test"].drop_duplicates("image").head(args.n_images)

pose = PoseEstimator(cfg["models"]["pose"], cfg["models"]["pose_fallback"], device=dev)
queries = [pc["owl_text_template"].format(p) for p in V.category_phrases]
owl = OWLv2(cfg["models"]["detector"], queries, device=dev)
sam = SAM2Segmenter(cfg["models"]["segmenter"], device=dev)
enc = CLIPEncoder(cfg["models"]["clip"], device=dev)
tc, ta, ts = enc.texts(V.category_phrases), enc.texts(V.affordance_phrases), enc.texts(V.scene_phrases)
head = load_ckpt(cfg, V, "typed", 0)
for _m in [owl.model, enc.model, head] + ([sam.model] if sam.ok else []):
    _m.requires_grad_(False)       # inference only (also required by FlopCounterMode's hooks)


def sync():
    if dev.startswith("cuda"):
        torch.cuda.synchronize()


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops() / 1e9


T = {k: [] for k in ["yolo", "owl", "sam", "clip", "inpaint", "factors", "head"]}
G = {}
for i, r in enumerate(rows.itertuples()):
    image = Image.open(r.image).convert("RGB")
    img = np.array(image)
    pbox = [r.x1, r.y1, r.x2, r.y2]
    sync(); t = time.perf_counter()
    (b, k), = list(pose.detect([r.image], batch=1))
    sync(); T["yolo"].append(time.perf_counter() - t)
    t = time.perf_counter()
    boxes, scores = owl(image)
    sync(); T["owl"].append(time.perf_counter() - t)
    sel = select_object(pbox, boxes, scores, np.arange(len(queries)), pc["det_score_agnostic"],
                        pc["det_center_dist_H"], pc["det_max_person_iou"])
    obox = sel[0] if sel is not None else np.array(pbox, np.float32)
    t = time.perf_counter()
    masks = sam(image, [pbox, obox.tolist()])
    sync(); T["sam"].append(time.perf_counter() - t)
    t = time.perf_counter()
    scene = remove_regions(img, masks[0] | masks[1], pc["scene_fill"], pc["mask_dilate_px"], pc["inpaint_max_side"])
    T["inpaint"].append(time.perf_counter() - t)
    t = time.perf_counter()
    e = enc.images([crop(img, obox, pc["crop_pad"]), scene])
    sync(); T["clip"].append(time.perf_counter() - t)
    t = time.perf_counter()
    kp, _, _ = match_to_gt(pbox, b, k, pc["pose_match_iou"])
    kn = normalize_keypoints(kp[None], np.array([pbox], np.float32))
    P, _ = batch_pose_predicates(kn)
    Rl = relation_factors(kn, [pbox], [obox], [masks[1]], [sel is not None], {})
    O = object_factors(e[:1], tc, ta, [sel is not None])
    S = phrase_scores(e[1:], ts)
    x = torch.tensor(np.concatenate([P, Rl, O, S], 1), dtype=torch.float32)
    T["factors"].append(time.perf_counter() - t)
    t = time.perf_counter()
    with torch.no_grad():
        head(x)
    T["head"].append(time.perf_counter() - t)
    if i == 0:   # FLOPs once (deterministic per input size)
        with torch.no_grad():
            px = owl.processor(images=image, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            G["owl"] = flops(lambda: owl.model(pixel_values=px, **owl._text))
            cp = enc.processor(images=[Image.fromarray(scene)] * 2, return_tensors="pt")["pixel_values"].to(dev, torch.float16)
            G["clip"] = flops(lambda: enc.model.get_image_features(pixel_values=cp))
            from ultralytics.utils.torch_utils import get_flops

            G["yolo"] = float(get_flops(pose.model.model, imgsz=640))   # ultralytics' own counter (GFLOPs)
            if sam.ok:
                inp = sam.processor(images=image, input_boxes=[[pbox, obox.tolist()]], return_tensors="pt").to(dev)
                G["sam"] = flops(lambda: sam.model(**inp, multimask_output=False))
            G["head"] = flops(lambda: head(x))

ms = {k: 1000 * float(np.mean(v[1:] if len(v) > 1 else v)) for k, v in T.items()}   # drop warm-up
total_ms = sum(ms.values())
total_g = sum(G.values())
out = dict(n_images=len(rows), device=torch.cuda.get_device_name(0) if dev.startswith("cuda") else "cpu",
           total_ms=total_ms, total_gflops=total_g, owl_ms=ms["owl"], owl_gflops=G.get("owl"),
           yolo_ms=ms["yolo"], sam_ms=ms["sam"], clip_ms=ms["clip"], inpaint_ms=ms["inpaint"],
           factors_ms=ms["factors"], head_ms=ms["head"], gflops=G,
           owl_share_ms=ms["owl"] / total_ms, owl_share_flops=G.get("owl", 0) / max(total_g, 1e-9))
save_json(out, resolve(cfg["paths"]["results"]) / "system_cost.json")
print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items() if k != "gflops"})

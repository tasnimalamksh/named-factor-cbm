"""Visual sanity check of the cached perception + factors.

debug/assets_grid_<ds>.png : 12 random instances - skeleton, GT person box, agnostic object box,
                             SAM-2 object mask, person crop, object crop, scene-only view
debug/factors_<ds>.txt     : the named factor vector (pose + relation + top object/scene) for 5 instances
"""
import _bootstrap  # noqa: F401

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from relcbm.perception.geometry import crop
from relcbm.perception.views import remove_regions
from relcbm.utils import Vocab, base_parser, cfg_from_args, debug_dir, feat_dir

SKEL = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
        (0, 5), (0, 6)]
args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
V = Vocab(cfg)
fd = feat_dir(cfg)
df = pd.read_parquet(fd / "index.parquet")
pose = np.load(fd / "pose.npz", allow_pickle=True)
obj = np.load(fd / "objects.npz", allow_pickle=True)
fac = np.load(fd / "factors.npz", allow_pickle=True)
rng = np.random.RandomState(args.seed)
pick = rng.choice(len(df), min(12, len(df)), replace=False)

fig, axes = plt.subplots(len(pick), 4, figsize=(10, 2.4 * len(pick)))
for row, i in zip(axes, pick):
    r = df.iloc[i]
    img = cv2.cvtColor(cv2.imread(r.image), cv2.COLOR_BGR2RGB)
    vis = img.copy()
    kp = pose["kpts"][i]
    for a, b in SKEL:
        if kp[a, 2] > 0.3 and kp[b, 2] > 0.3:
            cv2.line(vis, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), (0, 255, 0), 2)
    cv2.rectangle(vis, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (1, 115, 178), 2)
    person_m = cv2.imread(str(fd / "masks" / "person" / f"{r.inst_id}.png"), 0) > 0
    rm = person_m.copy()
    if obj["agn_valid"][i]:
        b = obj["agn_box"][i].astype(int)
        m = cv2.imread(str(fd / "masks" / "agn" / f"{r.inst_id}.png"), 0) > 0
        vis[m] = (0.5 * vis[m] + 0.5 * np.array([222, 143, 5])).astype(np.uint8)
        cv2.rectangle(vis, tuple(b[:2]), tuple(b[2:]), (222, 143, 5), 2)
        rm |= m
        oc = crop(img, obj["agn_box"][i], cfg["perception"]["crop_pad"])
        olab = V.categories[int(obj["agn_cat"][i])]
    else:
        oc, olab = np.full((10, 10, 3), 255, np.uint8), "no object"
    scene = remove_regions(img, rm, cfg["perception"]["scene_fill"])
    for ax, im, t in zip(row, [vis, crop(img, [r.x1, r.y1, r.x2, r.y2], 0.1), oc, scene],
                         [f"{r.cls}\npose_valid={bool(pose['pose_valid'][i])}", "person crop", f"object: {olab}",
                          "scene only"]):
        ax.imshow(im)
        ax.set_title(t, fontsize=7)
        ax.axis("off")
fig.tight_layout()
out = debug_dir(cfg) / f"assets_grid_{cfg['dataset']}.png"
fig.savefig(out, dpi=110)

lines = []
X = fac["X_agnostic"]
for i in pick[:5]:
    r = df.iloc[i]
    lines.append(f"=== {r.inst_id}  ({r.cls})")
    for g in ["pose", "rel"]:
        sl = V.slices[g]
        lines += [f"  {n:<34s} {v:7.3f}" for n, v in zip(V.factor_names[sl], X[i, sl])]
    for g in ["obj", "scene"]:
        sl = V.slices[g]
        top = np.argsort(-X[i, sl])[:3]
        lines += [f"  {V.factor_names[sl][j]:<34s} {X[i, sl][j]:7.3f}  (top-3 {g})" for j in top]
(debug_dir(cfg) / f"factors_{cfg['dataset']}.txt").write_text("\n".join(lines) + "\n")
print("wrote", out, "and", debug_dir(cfg) / f"factors_{cfg['dataset']}.txt")

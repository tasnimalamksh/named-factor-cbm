"""Stage 10: YOLO11-pose on full images, matched to GT person boxes. -> pose.npz"""
import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
from tqdm import tqdm

from relcbm.perception.pose import PoseEstimator, match_to_gt, normalize_keypoints
from relcbm.utils import base_parser, cfg_from_args, feat_dir, save_json, timed

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
fd = feat_dir(cfg)
out = fd / "pose.npz"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit
df = pd.read_parquet(fd / "index.parquet")
if args.limit:
    df = df.head(args.limit)
pc = cfg["perception"]
images = sorted(df.image.unique())

with timed("pose"):
    est = PoseEstimator(cfg["models"]["pose"], cfg["models"]["pose_fallback"], device=args.device)
    dets = {}
    for img, d in tqdm(zip(images, est.detect(images)), total=len(images), desc="yolo-pose"):
        dets[img] = d

N = len(df)
kpts = np.zeros((N, 17, 3), np.float32)
mbox = np.zeros((N, 4), np.float32)
miou = np.zeros(N, np.float32)
for i, r in enumerate(df.itertuples()):
    b, k = dets[r.image]
    kpts[i], mbox[i], miou[i] = match_to_gt([r.x1, r.y1, r.x2, r.y2], b, k, pc["pose_match_iou"])
gt = df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)
kn = normalize_keypoints(kpts, gt)
n_valid_kp = (kpts[..., 2] >= pc["kpt_conf"]).sum(1)
pose_valid = n_valid_kp >= pc["pose_valid_min_kpts"]
np.savez_compressed(out, inst_id=df.inst_id.to_numpy(), kpts=kpts, kpts_norm=kn, match_box=mbox,
                    match_iou=miou, pose_valid=pose_valid)
stats = dict(model=est.name, n=N, match_rate=float((miou >= pc["pose_match_iou"]).mean()),
             coverage_ge13=float(pose_valid.mean()), mean_valid_kpts=float(n_valid_kp.mean()))
save_json(stats, fd / "pose_stats.json")
print(stats)

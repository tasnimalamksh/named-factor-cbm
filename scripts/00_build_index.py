"""Stage 00: build the person-instance index for a dataset.

  python scripts/00_build_index.py --dataset stanford40                       # full
  python scripts/00_build_index.py --dataset stanford40 --per-class 12 6 6    # few-shot smoke subset
"""
import _bootstrap  # noqa: F401

from relcbm.data.datasets import LOADERS, subsample
from relcbm.utils import base_parser, cfg_from_args, feat_dir, save_json

ap = base_parser(__doc__)
ap.add_argument("--per-class", nargs=3, type=int, metavar=("TRAIN", "VAL", "TEST"), default=None,
                help="keep at most this many IMAGES per class in train / val / test")
args = ap.parse_args()
cfg = cfg_from_args(args)
out = feat_dir(cfg) / "index.parquet"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit
df = LOADERS[args.dataset](cfg)
full_counts = df.split.value_counts().to_dict()
if args.per_class:
    df = subsample(df, dict(zip(["train", "val", "test"], args.per_class)), seed=args.seed)
if args.limit:
    df = df.head(args.limit)
df = df.reset_index(drop=True)
df.to_parquet(out)
info = dict(dataset=args.dataset, full_split_counts=full_counts, used_split_counts=df.split.value_counts().to_dict(),
            n_images=int(df.image.nunique()), per_class=args.per_class, subset=bool(args.per_class or args.limit))
save_json(info, feat_dir(cfg) / "index_info.json")
print(info)

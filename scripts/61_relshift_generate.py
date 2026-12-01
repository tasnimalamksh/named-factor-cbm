"""Stage 61: generate the relational-shift benchmark and its factors.

Eligible: TEST instances of object-dependent classes with a detected (agnostic) object.
Conditions per instance (all deterministic, seeded):
  break    - object removed, donor from a DIFFERENT affordance group pasted in its place
  preserve - donor from the SAME affordance group, different category
  identity - donor of the SAME category (different instance): compositing-artifact control
  support  - object removed only
Under break/preserve/identity only the OBJECT factors change (read at the original box);
pose, relation and scene factors are identical. Under support the deployable pipeline is
re-run (OWLv2 re-detection -> SAM-2 -> relation predicates), so the support head can fire.
Degeneracy filters: OWLv2 (non-CLIP; primary) and CLIP category rank (secondary).
-> relshift.npz + edited images under relshift/<cond>/
"""
import _bootstrap  # noqa: F401

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from relcbm.benchmark.compositor import choose_donor, paste
from relcbm.factors.build import object_factors, phrase_scores, predicate_params, relation_factors
from relcbm.perception.clip_encoder import CLIPEncoder
from relcbm.perception.geometry import box_iou, crop
from relcbm.perception.objects import OWLv2, SAM2Segmenter, select_object
from relcbm.perception.views import remove_regions
from relcbm.utils import Vocab, base_parser, cfg_from_args, feat_dir, load_json, save_json

args = base_parser(__doc__).parse_args()
cfg = cfg_from_args(args)
vocab = Vocab(cfg)
fd = feat_dir(cfg)
pc, bc = cfg["perception"], cfg["benchmark"]
scale = cfg["factors"]["clip_logit_scale"]
out = fd / "relshift.npz"
if out.exists() and not args.force:
    print(f"{out} exists (use --force)")
    raise SystemExit

df = pd.read_parquet(fd / "index.parquet")
obj = np.load(fd / "objects.npz", allow_pickle=True)
pose = np.load(fd / "pose.npz", allow_pickle=True)
fac = np.load(fd / "factors.npz", allow_pickle=True)
clipc = np.load(fd / "clip.npz", allow_pickle=True)
assets = load_json(fd / "assets" / "assets.json")["assets"]
by_cat = {c: [a for a in assets if a["category"] == c] for c in vocab.categories}

elig = np.where((df.split == "test").to_numpy() & df.cls.isin(vocab.object_dependent).to_numpy()
                & obj["agn_valid"])[0]
if args.limit:
    elig = elig[: args.limit]
print(f"eligible test instances: {len(elig)}")
CONDS = ["break", "preserve", "identity", "support"]
for c in CONDS:
    (fd / "relshift" / c).mkdir(parents=True, exist_ok=True)

enc = CLIPEncoder(cfg["models"]["clip"], device=args.device)
queries = [pc["owl_text_template"].format(p) for p in vocab.category_phrases]
owl = OWLv2(cfg["models"]["detector"], queries, device=args.device)
sam = SAM2Segmenter(cfg["models"]["segmenter"], device=args.device)
_, rel_params = predicate_params(cfg)

n = len(elig)
EMB_D = clipc["emb_full"].shape[1]
R = {c: dict(ok=np.zeros(n, bool), donor_cat=np.full(n, -1), donor_src=np.array([""] * n, object),
             emb_obj=np.zeros((n, EMB_D), np.float32), emb_person=np.zeros((n, EMB_D), np.float32),
             emb_full=np.zeros((n, EMB_D), np.float32), deg_owl=np.zeros(n, bool), deg_clip=np.zeros(n, bool),
             owl_score=np.zeros(n, np.float32)) for c in CONDS}
sup_valid = np.zeros(n, bool)
sup_box = np.zeros((n, 4), np.float32)
sup_masks = [None] * n

for k, i in enumerate(tqdm(elig, desc="relshift")):
    r = df.iloc[i]
    img = np.array(Image.open(r.image).convert("RGB"))
    pbox = [r.x1, r.y1, r.x2, r.y2]
    obox = obj["agn_box"][i]
    m = cv2.imread(str(fd / "masks" / "agn" / f"{r.inst_id}.png"), cv2.IMREAD_GRAYSCALE) > 0
    removed = remove_regions(img, m, "inpaint", pc["mask_dilate_px"], pc["inpaint_max_side"])
    own_cat = vocab.canonical[r.cls]
    own_group = vocab.cat2group[own_cat]
    rng = np.random.RandomState(args.seed * 1_000_003 + int(i))
    edited = {}
    for c in ["break", "preserve", "identity"]:
        a = choose_donor(rng, own_cat, own_group, by_cat, vocab.cat2group, c)
        if a is None:
            continue
        rgba = cv2.cvtColor(cv2.imread(str(fd / a["path"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        ed, pb = paste(removed, rgba, obox, bc["feather_px"])
        edited[c] = (ed, pb)
        R[c]["ok"][k] = True
        R[c]["donor_cat"][k] = vocab.categories.index(a["category"])
        R[c]["donor_src"][k] = a["source"]
    edited["support"] = (removed, list(obox))
    R["support"]["ok"][k] = True

    for c, (ed, pb) in edited.items():
        cv2.imwrite(str(fd / "relshift" / c / f"{r.inst_id}.jpg"), cv2.cvtColor(ed, cv2.COLOR_RGB2BGR))
        e = enc.images([crop(ed, obox, pc["crop_pad"]), crop(ed, pbox, pc["crop_pad"]), ed])
        R[c]["emb_obj"][k], R[c]["emb_person"][k], R[c]["emb_full"][k] = e
        boxes, scores = owl(Image.fromarray(ed))
        if c == "support":
            sel = select_object(pbox, boxes, scores, np.arange(len(queries)), pc["det_score_agnostic"],
                                pc["det_center_dist_H"], pc["det_max_person_iou"])
            if sel is not None:
                sup_valid[k], sup_box[k] = True, sel[0]
                R[c]["emb_obj"][k] = enc.images([crop(ed, sel[0], pc["crop_pad"])])[0]
                sup_masks[k] = sam(Image.fromarray(ed), [sel[0].tolist()])[0]
            continue
        dc = R[c]["donor_cat"][k]
        near = box_iou(np.asarray(pb)[None], boxes)[0] >= 0.3 if len(boxes) else np.zeros(0, bool)
        s = float(scores[near, dc].max()) if near.any() else 0.0
        R[c]["owl_score"][k] = s
        R[c]["deg_owl"][k] = s < bc["owl_degenerate_thr"]
        cs = R[c]["emb_obj"][k] @ clipc["text_cat"].astype(np.float32).T
        R[c]["deg_clip"][k] = int((cs > cs[dc]).sum()) >= bc["clip_degenerate_topk"]

# ---- factor matrices per condition
X0 = fac["X_agnostic"][elig]
Xp0 = fac["X_prev"][elig]
osl = vocab.slices["obj"]
rsl = vocab.slices["rel"]
save = dict(elig=elig, inst_id=df.inst_id.to_numpy()[elig], X_orig=X0, Xprev_orig=Xp0)
ta = np.concatenate([clipc["text_action"], clipc["text_cat"]]).astype(np.float32)
for c in CONDS:
    X = X0.copy()
    valid = R[c]["ok"] if c != "support" else sup_valid
    X[:, osl] = object_factors(R[c]["emb_obj"], clipc["text_cat"], clipc["text_aff"], valid, scale)
    if c == "support":
        X[:, rsl] = relation_factors(pose["kpts_norm"][elig], df[["x1", "y1", "x2", "y2"]].to_numpy(np.float32)[elig],
                                     sup_box, sup_masks, sup_valid, rel_params, pc["kpt_conf"])
    Xp = np.concatenate([phrase_scores(R[c]["emb_person"], ta, None, scale),
                         phrase_scores(R[c]["emb_full"], clipc["text_scene"], None, scale)], 1)
    save[f"X_{c}"] = X
    save[f"Xprev_{c}"] = Xp
    for key in ["ok", "donor_cat", "donor_src", "deg_owl", "deg_clip", "owl_score"]:
        save[f"{c}_{key}"] = R[c][key]
save["support_redetected"] = sup_valid
np.savez_compressed(out, **save)

# ---- QC summary: degeneracy rates and agreement of the two filters (Cohen's kappa)
def kappa(a, b):
    a, b = np.asarray(a, bool), np.asarray(b, bool)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else 1.0


qc = dict(n_eligible=int(n), n_test=int((df.split == "test").sum()),
          support_redetection_rate=float(sup_valid.mean()) if n else None)
both_owl, both_clip = [], []
for c in ["break", "preserve", "identity"]:
    ok = R[c]["ok"]
    qc[c] = dict(n=int(ok.sum()), deg_owl=float(R[c]["deg_owl"][ok].mean()) if ok.any() else None,
                 deg_clip=float(R[c]["deg_clip"][ok].mean()) if ok.any() else None)
    both_owl += list(R[c]["deg_owl"][ok])
    both_clip += list(R[c]["deg_clip"][ok])
qc["filter_kappa"] = kappa(both_owl, both_clip) if both_owl else None
save_json(qc, fd / "relshift_qc.json")
print(qc)

"""Stage 81: paper figures from results JSONs and cached features (no hand-typed numbers).

paper/figures/fig_training.pdf     head training curves (mean ± SD over seeds)
paper/figures/fig_positive.pdf     (a) compositional HM / GZSL-AUC  (b) HICO-DET (if run)
paper/figures/fig_qualitative.png  original | object crop | object vanished | object swapped
paper/figures/fig_predictions.png  correct predictions with per-branch rationale
debug/benchmark_grid_new.png       8 rows x (original, break, preserve, support)
"""
import _bootstrap  # noqa: F401

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from relcbm.data.cache import FactorData, ckpt_path, load_ckpt
from relcbm.models.train import predict
from relcbm.utils import Vocab, base_parser, load_config, load_json, resolve, out_root

# seaborn "colorblind" (Okabe-Ito derived), fixed order: blue, orange, green
C_BLUE, C_ORANGE, C_GREEN = "#0173B2", "#DE8F05", "#029E73"
plt.rcParams.update({"font.family": ["DejaVu Serif", "DejaVu Sans"], "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": False})
FIG = out_root("paper") / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DBG = out_root("debug")
DBG.mkdir(exist_ok=True)
DS = [("stanford40", "Stanford-40"), ("voc2012", "VOC-2012")]
R = out_root("results")

ap = base_parser(__doc__, dataset_required=False)
ap.add_argument("--qual-dataset", default="stanford40")
args = ap.parse_args()


# ------------------------------------------------------------------ training curves
def fig_training():
    avail = [(d, n) for d, n in DS if (R / d / "train" / "typed.json").exists()]
    if not avail:
        return
    fig, axes = plt.subplots(len(avail), 1, figsize=(3.6, 2.4 * len(avail)), squeeze=False)
    for ax, (d, n) in zip(axes[:, 0], avail):
        J = load_json(R / d / "train" / "typed.json")
        hs = [r["history"] for r in J["per_seed"]]
        L = max(len(h) for h in hs)

        def arr(k):
            a = np.full((len(hs), L), np.nan)
            for i, h in enumerate(hs):
                a[i, :len(h)] = [e[k] for e in h]
            return a

        ep = np.arange(L)
        for k, c, lab in [("train_acc", C_BLUE, "train acc"), ("val_acc", C_GREEN, "val acc")]:
            a = arr(k)
            m, s = np.nanmean(a, 0), np.nanstd(a, 0)
            ax.plot(ep, m, color=c, lw=1.5, label=lab)
            ax.fill_between(ep, m - s, m + s, color=c, alpha=0.2, lw=0)
            ax.text(L - 1, m[-1] + 0.03, f"{m[-1]:.3f}", color="#333", ha="right", fontsize=8)
        lo = arr("loss")
        lo = lo / lo[:, :1]
        ax2 = ax.twinx()
        ax2.plot(ep, np.nanmean(lo, 0), color=C_ORANGE, ls="--", lw=1.2, label="loss (norm.)")
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("loss (normalized)", color=C_ORANGE)
        ax2.spines["right"].set_visible(True)
        ax.set_ylim(0, 1)
        ax.set_xlabel("epoch")
        ax.set_ylabel("accuracy")
        ax.set_title(f"{n} ({len(hs)} seeds)")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="lower right", frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_training.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ positive results
def fig_positive():
    comp = {d: load_json(R / d / "compositional.json")["summary"] for d, _ in DS if (R / d / "compositional.json").exists()}
    hico = load_json(R / "hico_det.json") if (R / "hico_det.json").exists() else None
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.6, 5.0))
    if comp:
        names = [n for d, n in DS if d in comp]
        keys = [("typed", "hm", "HM (typed)", C_BLUE), ("flat_mlp", "hm", "HM (flat CBM)", C_ORANGE),
                ("typed", "gzsl_auc", "GZSL-AUC (typed)", C_GREEN)]
        x = np.arange(len(names))
        w = 0.26
        for j, (v, k, lab, c) in enumerate(keys):
            vals = [comp[d][v][k]["mean"] if v in comp[d] else np.nan for d, _ in DS if d in comp]
            bars = a.bar(x + (j - 1) * w, vals, w - 0.02, color=c, label=lab)
            a.bar_label(bars, fmt="%.2f", fontsize=7, padding=1)
        a.set_xticks(x, names)
        a.set_ylim(0, 1.3)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
        a.set_ylabel("accuracy")
        a.legend(frameon=False, fontsize=7, ncol=2, loc="upper right")
    a.set_title("(a) Compositional generalization (H2)")
    if hico:
        cats = ["full", "rare", "nonrare"]
        x = np.arange(3)
        for j, (pre, lab, c) in enumerate([("", "all 87 factors", C_BLUE), ("poserel_", "pose+rel only (24)", C_ORANGE)]):
            vals = [hico.get(pre + k) for k in cats]
            err = np.array([[vals[i] - hico[f"{pre}{k}_ci"][0], hico[f"{pre}{k}_ci"][1] - vals[i]] for i, k in enumerate(cats)]).T \
                if all(f"{pre}{k}_ci" in hico for k in cats) else None
            b.bar(x + (j - 0.5) * 0.38, vals, 0.36, color=c, label=lab, yerr=err, capsize=3)
        b.set_xticks(x, ["Full", "Rare", "Non-Rare"])
        b.set_ylabel("mAP (known-box)")
        b.legend(frameon=False, fontsize=7)
        b.text(0.02, 0.97, f"rare retention {hico['retention']:.3f} vs {hico['poserel_retention']:.3f}",
               transform=b.transAxes, va="top", fontsize=7)
    else:
        b.text(0.5, 0.5, "HICO-DET not run\n(scripts/95_hico_det.py)", ha="center", va="center", transform=b.transAxes)
        b.axis("off")
    b.set_title("(b) External validity: HICO-DET (600 HOIs)")
    fig.tight_layout()
    fig.savefig(FIG / "fig_positive.pdf")
    plt.close(fig)


# ------------------------------------------------------------------ qualitative / benchmark grid
def rgb(path):
    return cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)


def fig_qualitative(ds):
    cfg = load_config(f"configs/{ds}.yaml")
    fd = out_root("features") / ds
    if not (fd / "relshift.npz").exists() or not ckpt_path(cfg, "typed", 0).exists():
        return
    V = Vocab(cfg)
    B = np.load(fd / "relshift.npz", allow_pickle=True)
    df = pd.read_parquet(fd / "index.parquet").set_index("inst_id")
    obj = np.load(fd / "objects.npz", allow_pickle=True)
    pos = {iid: k for k, iid in enumerate(obj["inst_id"])}
    m = load_ckpt(cfg, V, "typed", 0)
    P = {c: predict(m, B[f"X_{c}"]).argmax(1) for c in ["orig", "break", "support"]}
    y = df.loc[B["inst_id"], "label"].to_numpy()
    cs = B["X_orig"][:, V.slices["obj_cat"]]
    good = np.where((P["orig"] == y) & (P["break"] != y) & (P["support"] != y) & B["break_ok"] & ~B["break_deg_owl"])[0]
    pretty = lambda c: c.replace("_", " ")
    for name, rows in [("fig_qualitative.png", good[:3]), ("benchmark_grid_new.png", None)]:
        if name == "benchmark_grid_new.png":
            ok = np.where(B["break_ok"] & B["preserve_ok"])[0]
            rows = ok[:: max(1, len(ok) // 8)][:8]
            conds = ["orig", "break", "preserve", "support"]
            out = DBG / name
        else:
            conds = ["orig", "crop", "support", "break"]
            out = FIG / name
        if len(rows) == 0:
            continue
        fig, axes = plt.subplots(len(rows), 4, figsize=(9, 2.3 * len(rows)), squeeze=False)
        for r, k in enumerate(rows):
            iid = B["inst_id"][k]
            img = rgb(df.loc[iid, "image"])
            box = obj["agn_box"][pos[iid]].astype(int)
            for c_i, c in enumerate(conds):
                ax = axes[r, c_i]
                ax.axis("off")
                if c == "orig":
                    im = img.copy()
                    cv2.rectangle(im, tuple(box[:2]), tuple(box[2:]), (1, 115, 178), max(2, img.shape[1] // 120))
                    ax.imshow(im)
                    ok_ = "✓" if P["orig"][k] == y[k] else "✗"
                    ax.set_title(f"original\npred: {pretty(V.classes[P['orig'][k]])} {ok_}", fontsize=8)
                elif c == "crop":
                    ax.imshow(img[box[1]:box[3], box[0]:box[2]])
                    ax.set_title(f"object crop\n(reads: {V.categories[int(cs[k].argmax())]})", fontsize=8)
                else:
                    ax.imshow(rgb(fd / "relshift" / c / f"{iid}.jpg"))
                    if c in P:
                        pred = pretty(V.classes[P[c][k]])
                    else:
                        pred = pretty(V.classes[predict(m, B[f"X_{c}"][k:k + 1]).argmax()])
                    if c == "support":
                        t = "object vanished"
                    else:
                        t = f"object → {V.categories[int(B[f'{c}_donor_cat'][k])]}"
                    ax.set_title(f"{t}\npred: {pred}", fontsize=8)
        fig.tight_layout()
        fig.savefig(out, dpi=150)
        plt.close(fig)


def fig_predictions(ds):
    cfg = load_config(f"configs/{ds}.yaml")
    if not ckpt_path(cfg, "typed", 0).exists():
        return
    D = FactorData(cfg)
    V = D.vocab
    df = pd.read_parquet(out_root("features") / ds / "index.parquet")
    m = load_ckpt(cfg, V, "typed", 0)
    te = D.idx["test"]
    X = D.X["agnostic"][te]
    pred = predict(m, X).argmax(1)
    ok = np.where((pred == D.y[te]) & D.obj_valid["agnostic"][te] & D.pose_valid[te])[0]
    rng = np.random.RandomState(1)
    pick = []
    for c in rng.permutation(np.unique(D.y[te][ok])):          # one per class for variety
        pick.append(ok[D.y[te][ok] == c][0])
        if len(pick) == 6:
            break
    if not pick:
        return
    x = torch.tensor(X[pick], dtype=torch.float32, requires_grad=True)
    L = m(x)["logits"]
    L.gather(1, torch.tensor(pred[pick])[:, None]).sum().backward()
    contrib = ((x - m.std.mean) * x.grad).detach().numpy()
    fig, axes = plt.subplots(2, 3, figsize=(7, 5))
    for ax, j, cb in zip(axes.flat, pick, contrib):
        r = df.iloc[te[j]]
        img = rgb(r.image)
        cv2.rectangle(img, (int(r.x1), int(r.y1)), (int(r.x2), int(r.y2)), (1, 115, 178), max(2, img.shape[1] // 150))
        ax.imshow(img)
        ax.axis("off")
        ps = V.slices["pose"]
        top_pose = V.factor_names[ps.start + int(np.argmax(cb[ps]))].split(":")[1]
        obj = V.categories[int(np.argmax(X[j, V.slices["obj_cat"]]))]
        ax.set_title(f"{V.classes[pred[j]].replace('_', ' ')} ✓\npose: {top_pose}\nobject: {obj}", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_predictions.png", dpi=150)
    plt.close(fig)


fig_training()
fig_positive()
fig_qualitative(args.qual_dataset)
fig_predictions(args.qual_dataset)
print("figures ->", FIG, "and", DBG)

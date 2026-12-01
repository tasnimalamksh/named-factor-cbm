"""Head training: AdamW, early stopping on validation macro-mAP, concept-space scene
augmentation (context swap + counterfactual neutralisation), auxiliary per-branch losses,
branch decorrelation and L1 sparsity. Runs on cached factor tensors in seconds."""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..eval.metrics import accuracy, macro_map
from ..utils import set_seed
from .variants import VARIANTS, build


def _corr2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a = a.flatten() - a.mean()
    b = b.flatten() - b.mean()
    return (a @ b / (a.norm() * b.norm() + 1e-8)) ** 2


def scene_augment(x, scene_sl, scene_mean, p_swap, p_neutral, gen):
    """Concept-space context augmentation on the scene columns only."""
    B = x.shape[0]
    a, b = scene_sl.start, scene_sl.stop
    r = torch.rand(B, generator=gen)
    perm = torch.randperm(B, generator=gen)
    swap = r < p_swap
    neut = (r >= p_swap) & (r < p_swap + p_neutral)
    x = x.clone()
    x[swap, a:b] = x[perm][swap, a:b]
    x[neut, a:b] = scene_mean
    return x


def loss_fn(model, out, y, sup_t, tcfg):
    loss = F.cross_entropy(out["logits"], y)
    branches = getattr(model, "branches", None)
    if branches:
        for bname in branches:
            loss = loss + tcfg["alpha"][bname] * F.cross_entropy(out[bname], y)
        keys = list(branches)
        pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
        if pairs:
            loss = loss + tcfg["lambda_decorr"] * sum(_corr2(out[i], out[j]) for i, j in pairs) / len(pairs)
        if "support" in out and sup_t is not None:
            loss = loss + tcfg["alpha_support"] * F.cross_entropy(out["support"], sup_t)
    l1 = sum(m.weight.abs().sum() for m in model.modules() if isinstance(m, nn.Linear))
    return loss + tcfg["beta_l1"] * l1


@torch.no_grad()
def predict(model, X, batch=4096, key="logits"):
    model.eval()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    outs = [model(X[i:i + batch])[key] for i in range(0, len(X), batch)]
    return torch.cat(outs).cpu().numpy()


@torch.no_grad()
def predict_all(model, X):
    model.eval()
    out = model(torch.as_tensor(np.asarray(X), dtype=torch.float32))
    return {k: v.cpu().numpy() for k, v in out.items()}


def train_head(variant, vocab, cfg, X_tr, y_tr, X_va, y_va, seed, obj_valid_tr=None, scene_sl=None,
               prev_split=None, exclude=(), log_every=0):
    """Train one head. `exclude` = class indices held out (compositional split).
    Returns (model, history list of dicts, info dict)."""
    tcfg = cfg["train"]
    set_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    v = VARIANTS[variant]
    X_tr = np.asarray(X_tr, np.float32)
    keep = ~np.isin(y_tr, list(exclude))
    X_tr, y_tr = X_tr[keep], np.asarray(y_tr)[keep]
    if obj_valid_tr is not None:
        obj_valid_tr = np.asarray(obj_valid_tr)[keep]
    va_keep = ~np.isin(y_va, list(exclude))
    X_va_, y_va_ = np.asarray(X_va, np.float32)[va_keep], np.asarray(y_va)[va_keep]

    mean, std = X_tr.mean(0), X_tr.std(0)
    model = build(variant, vocab, mean, std, cfg["model"], n_in=X_tr.shape[1], prev_split=prev_split)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.from_numpy(X_tr)
    yt = torch.from_numpy(y_tr).long()
    st = torch.from_numpy(obj_valid_tr.astype(np.int64)) if obj_valid_tr is not None else None
    if scene_sl is None:
        scene_sl = vocab.slices["scene"]
    scene_mean = torch.from_numpy(mean[scene_sl])
    eval_classes = [c for c in range(vocab.n_classes) if c not in set(exclude)]

    best, best_state, wait, hist = -1.0, None, 0, []
    for ep in range(tcfg["epochs"]):
        model.train()
        perm = torch.randperm(len(Xt), generator=gen)
        tot, nb = 0.0, 0
        for i in range(0, len(Xt), tcfg["batch_size"]):
            idx = perm[i:i + tcfg["batch_size"]]
            xb = Xt[idx]
            if v.get("scene_aug"):
                xb = scene_augment(xb, scene_sl, scene_mean, tcfg["scene_swap_p"], tcfg["scene_neutral_p"], gen)
            out = model(xb)
            loss = loss_fn(model, out, yt[idx], st[idx] if st is not None else None, tcfg)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
            nb += 1
        lt = predict(model, X_tr)
        lv = predict(model, X_va_)
        rec = dict(epoch=ep, loss=tot / max(nb, 1), train_acc=accuracy(lt, y_tr), val_acc=accuracy(lv, y_va_),
                   val_map=macro_map(lv, y_va_, classes=eval_classes))
        hist.append(rec)
        if log_every and ep % log_every == 0:
            print(f"  ep{ep:3d} loss {rec['loss']:.3f} train {rec['train_acc']:.3f} val {rec['val_acc']:.3f} "
                  f"mAP {rec['val_map']:.3f}", flush=True)
        if rec["val_map"] > best + 1e-6:
            best, best_state, wait = rec["val_map"], copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)
    model.eval()
    info = dict(best_val_map=best, epochs_run=len(hist), best_epoch=int(np.argmax([h["val_map"] for h in hist])))
    return model, hist, info

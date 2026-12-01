"""Metrics: accuracy, macro-mAP, RRA_kappa, FoM, calibrated GZSL, effective rank, Gini."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score


def accuracy(logits, y) -> float:
    y = np.asarray(y)
    if len(y) == 0:
        return float("nan")
    return float((np.asarray(logits).argmax(1) == y).mean())


def macro_map(logits, y, classes=None) -> float:
    logits, y = np.asarray(logits), np.asarray(y)
    classes = range(logits.shape[1]) if classes is None else classes
    aps = [average_precision_score(y == c, logits[:, c]) for c in classes if (y == c).any()]
    return float(np.mean(aps)) if aps else float("nan")


def topk_acc(logits, y, k) -> float:
    top = np.argsort(-np.asarray(logits), 1)[:, :k]
    return float(np.mean([yy in t for yy, t in zip(y, top)])) if len(y) else float("nan")


def hm(a, b) -> float:
    a, b = float(a), float(b)
    return 0.0 if a <= 0 or b <= 0 else 2 * a * b / (a + b)


# ----------------------------------------------------------------- relational benchmark
def rra_kappa(credit, chance) -> float:
    """Chance-corrected relational-redirection accuracy.
    credit_i = 1 if the re-predicted class's canonical object lies in the donor's affordance
    group; chance_i = fraction of classes whose canonical object is in that group.
    RRA_kappa = (mean credit - mean chance) / (1 - mean chance): 0 = chance, <0 worse."""
    credit, chance = np.asarray(credit, float), np.asarray(chance, float)
    if len(credit) == 0:
        return float("nan")
    pe = chance.mean()
    return float((credit.mean() - pe) / max(1 - pe, 1e-9))


def fom(rra, preserve_retention) -> float:
    """Pre-registered figure of merit: harmonic mean of RRA_kappa and preserve-retention."""
    return hm(rra, preserve_retention)


# ----------------------------------------------------------------- GZSL (calibrated stacking)
def gzsl_curve(logits, y, unseen: list[int], grid: int = 201):
    """Calibrated stacking (Chao et al. 2016): subtract gamma from SEEN class scores.
    Returns arrays (gammas, acc_seen, acc_unseen)."""
    logits, y = np.asarray(logits, float), np.asarray(y)
    C = logits.shape[1]
    seen_mask = np.ones(C, bool)
    seen_mask[unseen] = False
    is_u = np.isin(y, unseen)
    span = float(np.abs(logits).max()) * 2 + 1
    gammas = np.linspace(-span, span, grid)
    acc_s, acc_u = [], []
    for g in gammas:
        adj = logits - g * seen_mask[None]
        p = adj.argmax(1)
        acc_s.append(float((p[~is_u] == y[~is_u]).mean()) if (~is_u).any() else np.nan)
        acc_u.append(float((p[is_u] == y[is_u]).mean()) if is_u.any() else np.nan)
    return gammas, np.array(acc_s), np.array(acc_u)


def gzsl_auc(acc_s, acc_u) -> float:
    """Area under the seen-unseen curve (AUSUC). Inputs must be in increasing-gamma order,
    along which acc_unseen is non-decreasing and acc_seen non-increasing."""
    xs, ys = np.asarray(acc_u, float), np.asarray(acc_s, float)
    xs = np.maximum.accumulate(xs)
    ys = np.minimum.accumulate(ys)
    trap = getattr(np, "trapezoid", None) or np.trapz
    return float(trap(ys, xs))


def gamma_at_best_hm(gammas, acc_s, acc_u) -> float:
    h = np.array([hm(s, u) for s, u in zip(acc_s, acc_u)])
    return float(gammas[int(np.nanargmax(h))])


def eval_at_gamma(logits, y, unseen, gamma):
    logits, y = np.asarray(logits, float), np.asarray(y)
    seen_mask = np.ones(logits.shape[1], bool)
    seen_mask[unseen] = False
    p = (logits - gamma * seen_mask[None]).argmax(1)
    is_u = np.isin(y, unseen)
    s = float((p[~is_u] == y[~is_u]).mean())
    u = float((p[is_u] == y[is_u]).mean())
    return s, u, hm(s, u)


# ----------------------------------------------------------------- representation diagnostics
def participation_ratio(X) -> float:
    """Effective rank (Σλ)^2 / Σλ^2 of the covariance eigenvalues."""
    X = np.asarray(X, float)
    X = X - X.mean(0)
    ev = np.clip(np.linalg.eigvalsh(np.cov(X, rowvar=False)), 0, None)
    return float(ev.sum() ** 2 / max((ev ** 2).sum(), 1e-12))


def mean_pairwise_corr(X) -> float:
    X = np.asarray(X, float)
    keep = X.std(0) > 1e-9
    C = np.corrcoef(X[:, keep], rowvar=False)
    iu = np.triu_indices_from(C, 1)
    return float(np.nanmean(C[iu]))


def gini(w) -> float:
    w = np.sort(np.abs(np.asarray(w, float)))
    n = len(w)
    if w.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ w / (n * w.sum()))


def mean_spearman(contrib, effect) -> float:
    rs = []
    for c, e in zip(contrib, effect):
        if np.std(c) > 0 and np.std(e) > 0:
            rs.append(spearmanr(c, e).statistic)
    return float(np.mean(rs)) if rs else float("nan")

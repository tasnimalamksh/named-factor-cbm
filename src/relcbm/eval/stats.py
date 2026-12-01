"""Statistics: instance bootstrap CIs, exact McNemar, Holm-Bonferroni, bootstrap TOST."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest


def bootstrap_ci(stat_fn, *arrays, n_boot=2000, seed=0, alpha=0.05):
    """Percentile CI of stat_fn(*resampled arrays) with paired instance resampling."""
    rng = np.random.RandomState(seed)
    n = len(arrays[0])
    vals = []
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        vals.append(stat_fn(*[np.asarray(a)[idx] for a in arrays]))
    vals = np.asarray(vals, float)
    return float(np.nanpercentile(vals, 100 * alpha / 2)), float(np.nanpercentile(vals, 100 * (1 - alpha / 2)))


def mcnemar(correct_a, correct_b) -> dict:
    """Exact McNemar test on paired binary outcomes."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    n01 = int((a & ~b).sum())
    n10 = int((~a & b).sum())
    p = 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue
    return dict(n_a_only=n01, n_b_only=n10, p=float(p))


def holm(pvals: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for a dict {name: p}."""
    names = sorted(pvals, key=lambda k: pvals[k])
    m = len(names)
    adj, running = {}, 0.0
    for i, k in enumerate(names):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        adj[k] = running
    return adj


def tost_bootstrap(diff_fn, *arrays, margin=0.03, n_boot=2000, seed=0):
    """Two one-sided tests via the bootstrap 90% CI: equivalent iff CI within ±margin."""
    lo, hi = bootstrap_ci(diff_fn, *arrays, n_boot=n_boot, seed=seed, alpha=0.10)
    return dict(ci90=[lo, hi], margin=margin, equivalent=bool(lo > -margin and hi < margin))

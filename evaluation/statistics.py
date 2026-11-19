"""Confidence intervals, effect sizes and robust aggregates over seeds."""

import numpy as np


def bootstrap_ci(values, n_boot=10000, ci=0.95, seed=0):
    """Bootstrap CI on the mean over independent training seeds."""
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(values, size=len(values), replace=True).mean()
                      for _ in range(n_boot)])
    alpha = (1.0 - ci) / 2.0
    return (float(np.percentile(means, 100 * alpha)),
            float(np.percentile(means, 100 * (1 - alpha))))


def cohens_d(a, b):
    """Pooled standard-deviation effect size between two independent conditions."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    pooled = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
                     / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def iqm(values):
    """Interquartile mean, a robust location aggregate (Agarwal et al. 2021)."""
    v = np.sort(np.asarray(values, dtype=np.float64))
    q1, q3 = len(v) // 4, 3 * len(v) // 4
    return float(v[q1:q3].mean()) if q1 < q3 else float(v.mean())


def summarize_seeds(values, ci=0.95, n_boot=10000, seed=0):
    values = np.asarray(values, dtype=np.float64)
    lo, hi = bootstrap_ci(values, n_boot=n_boot, ci=ci, seed=seed)
    return {
        "n": len(values),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
        "median": float(np.median(values)),
        "iqm": iqm(values),
        "ci_low": lo,
        "ci_high": hi,
    }

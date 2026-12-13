"""Confidence intervals, effect sizes and robust aggregates over seeds."""

import numpy as np


def bootstrap_ci(values, n_boot=10000, ci=0.95, seed=0):
    """Bootstrap CI on the mean over independent training seeds."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError("bootstrap_ci requires a nonempty finite vector")
    if not 0 < ci < 1 or not isinstance(n_boot, (int, np.integer)) or n_boot < 1:
        raise ValueError("bootstrap_ci requires 0 < ci < 1 and positive n_boot")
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
    if v.ndim != 1 or not v.size or not np.isfinite(v).all():
        raise ValueError("iqm requires a nonempty finite vector")
    lower, upper = len(v) * 0.25, len(v) * 0.75
    start, stop = int(np.floor(lower)), int(np.ceil(upper))
    total = v[start:stop].sum()
    total -= (lower - start) * v[start]
    total -= (stop - upper) * v[stop - 1]
    return float(total / (upper - lower))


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


def paired_difference(a, b, ci=0.95, n_boot=10000, seed=0):
    """Paired (per-seed) comparison of condition a minus condition b.

    ``a`` and ``b`` must be aligned by the same root seeds. Returns the mean paired
    difference, its bootstrap CI, and a paired Cohen's d.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not a.size:
        raise ValueError("paired_difference requires nonempty, equal-length vectors")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired_difference requires finite values")
    d = a - b
    lo, hi = bootstrap_ci(d, ci=ci, n_boot=n_boot, seed=seed)
    return {
        "n": len(d),
        "mean_diff": float(d.mean()),
        "ci_low": lo,
        "ci_high": hi,
        "paired_cohens_d": paired_cohens_d(a, b),
    }


def paired_cohens_d(a, b):
    """Cohen's dz; undefined for fewer than two pairs or zero difference spread."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("paired_cohens_d requires finite, equal-length vectors")
    d = a - b
    if len(d) < 2:
        return None
    sd = d.std(ddof=1)
    return float(d.mean() / sd) if sd > 0 else None

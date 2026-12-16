"""Reusable dependence-robust inference helpers (revision).

Same estimators as robust_inference.py: circular moving-block bootstrap of the
mean weekly effect and a Newey-West (Bartlett) HAC interval.  Block length
b = 4 is the manuscript's prespecified choice.
"""
import numpy as np
from scipy.stats import norm

SEED = 20260730
N_BOOT = 50000


def cbb_ci(x, block=4, n_boot=N_BOOT, seed=SEED, level=0.95):
    """Circular moving-block bootstrap CI for the mean of a weekly series."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    block = max(1, min(int(block), n))
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, k))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    boot = x[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(x.mean()), float(np.quantile(boot, a)), float(np.quantile(boot, 1 - a))


def hac_ci(x, lag=None, level=0.95):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if lag is None:
        lag = min(n - 1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    u = x - x.mean()
    lrv = float(u @ u / n)
    for h in range(1, lag + 1):
        lrv += 2 * (1 - h / (lag + 1)) * float(u[h:] @ u[:-h] / n)
    se = np.sqrt(max(lrv, 0.0) / n)
    z = norm.ppf(0.5 + level / 2)
    return float(x.mean()), float(x.mean() - z * se), float(x.mean() + z * se)


def weekly_pct(treat, ref):
    treat, ref = np.asarray(treat, float), np.asarray(ref, float)
    return 100.0 * (treat / ref - 1.0)


def effect_row(label, treat, ref, block=4, **extra):
    """Mean weekly % effect of treat vs ref with CBB and HAC intervals."""
    e = weekly_pct(treat, ref)
    m, lo, hi = cbb_ci(e, block)
    _, hlo, hhi = hac_ci(e)
    return {"comparison": label, "mean_weekly_pct": m, "cbb_lo": lo, "cbb_hi": hi,
            "hac_lo": hlo, "hac_hi": hhi,
            "aggregate_pct": 100.0 * (np.sum(treat) / np.sum(ref) - 1.0),
            "favorable_weeks": int((e < 0).sum()), "n_weeks": len(e),
            "worst_week_pct": float(e.max()), **extra}


def diff_row(label, x, block=4, **extra):
    """Mean of an arbitrary weekly series (e.g. km saved) with intervals."""
    x = np.asarray(x, dtype=float)
    m, lo, hi = cbb_ci(x, block)
    _, hlo, hhi = hac_ci(x)
    return {"quantity": label, "mean": m, "cbb_lo": lo, "cbb_hi": hi,
            "hac_lo": hlo, "hac_hi": hhi, "min_week": float(x.min()),
            "max_week": float(x.max()), "n_weeks": len(x), **extra}

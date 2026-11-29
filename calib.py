"""
Discrimination and calibration metrics (Van Calster et al. framework), plus a
patient-level bootstrap.

  calibration intercept : a in  logit P(y=1) = a + logit(p)   (logit(p) is an OFFSET)
  calibration slope     : b in  logit P(y=1) = c + b * logit(p)
  ECE                   : 10 EQUAL-WIDTH bins on [0,1], weighted mean |observed - mean p|
  O/E                   : observed events / sum of predicted probabilities
  Brier                 : mean (p - y)^2

The two logistic fits are solved by Newton's method in numpy rather than
statsmodels: the bootstrap calls them tens of thousands of times. The tests
check both against statsmodels GLM.
"""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

ECE_BINS = 10               # EQUAL-WIDTH on [0,1]; avoids the tie-ordering problem of sorted bins
P_CLIP = 1e-6
NEWTON_ITERS = 100
NEWTON_TOL = 1e-10
METRIC_NAMES = ["auc", "brier", "ece", "oe", "intercept", "slope"]


def logit(p):
    p = np.clip(np.asarray(p, float), P_CLIP, 1 - P_CLIP)
    return np.log(p / (1 - p))


def calibration_intercept(y, p):
    """Calibration in the large: y ~ 1 with logit(p) as an OFFSET. NaN if it
    does not converge (for example every outcome identical)."""
    y, off = np.asarray(y, float), logit(p)
    a = 0.0
    for _ in range(NEWTON_ITERS):
        q = expit(a + off)
        hess = np.sum(q * (1 - q))
        if not hess > 0:
            return float("nan")
        step = np.clip(np.sum(y - q) / hess, -5.0, 5.0)
        a += step
        if abs(step) < NEWTON_TOL:
            return float(a)
    return float("nan")


def calibration_slope(y, p):
    """Coefficient of logit(p) in y ~ 1 + logit(p). NaN on separation or a
    constant predictor, where the slope is not defined."""
    y = np.asarray(y, float)
    X = np.column_stack([np.ones(len(y)), logit(p)])
    b = np.zeros(2)
    for _ in range(NEWTON_ITERS):
        q = expit(X @ b)
        H = (X * (q * (1 - q))[:, None]).T @ X
        try:
            step = np.linalg.solve(H, X.T @ (y - q))
        except np.linalg.LinAlgError:
            return float("nan")
        if not np.all(np.isfinite(step)):
            return float("nan")
        b += step
        if np.max(np.abs(step)) < NEWTON_TOL:
            return float(b[1])
    return float("nan")


def ece_equal_width(y, p, bins=ECE_BINS):
    """Expected calibration error, 10 equal-width bins on [0,1]. p == 1 goes in the top bin."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def auc(y, p):
    """Mann-Whitney AUC with average ranks for ties (same as sklearn's roc_auc_score)."""
    y = np.asarray(y)
    n1 = int(y.sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(p)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def all_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p, float)
    return {"auc": auc(y, p), "brier": float(np.mean((p - y) ** 2)), "ece": ece_equal_width(y, p),
            "oe": float(y.sum() / np.sum(p)), "intercept": calibration_intercept(y, p),
            "slope": calibration_slope(y, p)}


def bootstrap_metrics(y, preds, groups, n_boot, seed):
    """Bootstrap over GROUPS (a patient, or a duplicate-image pair counted once).
    `preds` maps key -> probability vector; every key is scored on the SAME
    resamples. Returns key -> metric -> (2.5th, 97.5th percentile).
    This is evaluation uncertainty of the pooled out-of-fold predictions only;
    it does not refit the models, so fitting variability is not in the interval."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    _, inv = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(inv == g) for g in range(inv.max() + 1)]
    n_groups = len(members)
    draws = {k: {m: [] for m in METRIC_NAMES} for k in preds}
    for _ in range(n_boot):
        idx = np.concatenate([members[g] for g in rng.integers(0, n_groups, n_groups)])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            continue
        for k, p in preds.items():
            mm = all_metrics(yb, p[idx])
            for m in METRIC_NAMES:
                draws[k][m].append(mm[m])
    return {k: {m: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)))
                for m, v in d.items()} for k, d in draws.items()}

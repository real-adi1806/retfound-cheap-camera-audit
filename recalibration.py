"""
Can a clinic fix a cheap camera's calibration drift with a few local photos?

1. Rebuilds the audit's pooled out-of-fold predictions from the CACHED
   embeddings (no images, no GPU) and checks them against
   results/metrics_by_tier.csv, so every number below sits on the same
   predictions as the audit.
2. For the severe and extreme tiers, simulates a clinic that has N local
   labelled patients photographed with the cheap camera. Using only those N,
   it refits (i) the intercept alone and (ii) intercept and slope on the model's
   degraded-image logit, then scores the REST of the cohort. Local and rest are
   disjoint at the group level: a duplicate-image pair is drawn together or
   not at all, and counts as one patient towards N.

Each draw uses the same local patients for both tiers and both methods, so the
comparisons are paired. "Before" is the uncorrected model on the same rest set.

Simplification, stated in RESULTS.md: the pooled out-of-fold predictions come
from five fold models, not one deployed model; and the clinic's patients come
from the same hospital as the training data, so only the camera has changed.

USAGE
    .venv/bin/python recalibration.py                  # 1,000 draws per N, about 2 minutes on CPU
    .venv/bin/python recalibration.py --draws 200
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from audit_retfound_degradation import ECE_MAX, INTERCEPT_ABS_MAX, OE_RANGE, SLOPE_RANGE
from calib import METRIC_NAMES, all_metrics, logit
from camera import CAMERA_VERSION, SEED, TIERS
from crossfit import group_ids, oof_predictions

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
CACHE = HERE / "cache"

SIM_TIERS = ("severe", "extreme")
LOCAL_NS = (25, 50, 100, 200, 400)
N_DRAWS = 1000
SIM_SEED = SEED + 7
METHODS = ("before", "intercept", "intercept+slope")
NEWTON_ITERS = 100
NEWTON_TOL = 1e-10
CHECK_TOL = 1e-4            # metrics_by_tier.csv is written to 5 decimals


# ---------------------------------------------------------------------------
# 1. Rebuild the audit's predictions from the cache
# ---------------------------------------------------------------------------
def load_patient_embeddings(patients, conditions, cache_dir=CACHE):
    """Patient-level embeddings (mean of L and R), refusing any cache file whose
    manifest does not match this cohort's patient order and camera version."""
    ids_sha = hashlib.sha256(",".join(patients.patient_id).encode()).hexdigest()[:16]
    n = len(patients)
    out = {}
    for c in conditions:
        stem = "emb_%s" % c.replace("@", "-")
        mf = json.loads((cache_dir / (stem + ".json")).read_text())
        if mf["ids_sha"] != ids_sha or mf["condition"] != c or mf["camera"] != CAMERA_VERSION:
            raise RuntimeError("cache manifest mismatch for %s" % c)
        out[c] = np.load(cache_dir / (stem + ".npy")).reshape(n, 2, -1).mean(axis=1)
    return out


def audit_check(res, metrics_csv, conditions):
    """Largest absolute difference between the rebuilt metrics and the audit's
    own table, over Model A and Model B at each condition."""
    ref = pd.read_csv(metrics_csv)
    worst = 0.0
    for c in conditions:
        r = ref[(ref.condition == c) & (ref.model == "B_age_sex_image_score")].iloc[0]
        mm = all_metrics(res["y"], res["pb"][c])
        worst = max(worst, max(abs(mm[m] - r[m]) for m in METRIC_NAMES))
    ra = ref[ref.model == "A_age_sex"].iloc[0]
    ma = all_metrics(res["y"], res["pa"])
    return max(worst, max(abs(ma[m] - ra[m]) for m in METRIC_NAMES))


def predictions_frame(patients, res, conditions):
    df = pd.DataFrame({"patient_id": patients.patient_id, "group": res["groups"],
                       "fold": res["fold_of"] + 1, "label": res["y"], "age": patients.age,
                       "sex": patients.sex, "p_A": res["pa"]})
    for c in conditions:
        df["p_B_%s" % c] = res["pb"][c]
    return df


# ---------------------------------------------------------------------------
# 2. Local recalibration
# ---------------------------------------------------------------------------
def fit_recalibration(y, lp, method):
    """Logistic recalibration on the logit lp, fitted by Newton's method.
    'intercept': y ~ offset(lp) + a, returns (a, 1).
    'intercept+slope': y ~ a + b * lp, returns (a, b).
    Returns (nan, nan) if the fit does not converge (one class only, or separation)."""
    y, lp = np.asarray(y, float), np.asarray(lp, float)
    if y.min() == y.max():
        return float("nan"), float("nan")
    X = np.column_stack([np.ones(len(y)), lp])
    b = np.array([0.0, 1.0])
    free = [0] if method == "intercept" else [0, 1]
    for _ in range(NEWTON_ITERS):
        q = expit(X @ b)
        g = X[:, free].T @ (y - q)
        H = (X[:, free] * (q * (1 - q))[:, None]).T @ X[:, free]
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan"), float("nan")
        if not np.all(np.isfinite(step)) or np.max(np.abs(b)) > 50:
            return float("nan"), float("nan")
        b[free] += step
        if np.max(np.abs(step)) < NEWTON_TOL:
            return float(b[0]), float(b[1])
    return float("nan"), float("nan")


def group_members(groups):
    _, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.flatnonzero(np.diff(inv[order])) + 1
    return np.split(order, bounds)


def draw_local(members, n_local, rng):
    """Boolean mask of local patients: n_local GROUPS drawn without replacement,
    so a duplicate-image pair is either wholly local or wholly in the rest."""
    pick = rng.choice(len(members), n_local, replace=False)
    mask = np.zeros(sum(len(m) for m in members), bool)
    mask[np.concatenate([members[g] for g in pick])] = True
    return mask


def simulate(y, groups, logits, ns=LOCAL_NS, n_draws=N_DRAWS, seed=SIM_SEED):
    """One row per (tier, N, draw, method). `logits` maps tier -> the model's
    logit on that tier's degraded images for every patient."""
    rng = np.random.default_rng(seed)
    members = group_members(groups)
    rows = []
    for n_local in ns:
        for d in range(n_draws):
            loc = draw_local(members, n_local, rng)
            rest = ~loc
            for tier, lp in logits.items():
                for method in METHODS:
                    a, b = (0.0, 1.0) if method == "before" else fit_recalibration(y[loc], lp[loc], method)
                    row = {"tier": tier, "N": n_local, "draw": d, "method": method, "fit_a": a, "fit_b": b,
                           "n_local_patients": int(loc.sum()), "n_rest": int(rest.sum()),
                           "local_events": int(y[loc].sum())}
                    if np.isfinite(a):
                        row.update(all_metrics(y[rest], expit(a + b * lp[rest])))
                    rows.append(row)
    return pd.DataFrame(rows)


def inside_flags(df):
    return ((df.slope.between(*SLOPE_RANGE)) & (df.intercept.abs() <= INTERCEPT_ABS_MAX)
            & (df.oe.between(*OE_RANGE)) & (df.ece <= ECE_MAX))


def summarise(draws):
    """Median and 90% range (5th to 95th percentile) per tier, N and method, plus
    the share of draws (simulated clinics) inside all four calibration limits."""
    d = draws.assign(inside=inside_flags(draws))
    out = []
    for (tier, n_local, method), g in d.groupby(["tier", "N", "method"], sort=False):
        ok = g.dropna(subset=["intercept"])
        row = {"tier": tier, "N": n_local, "method": method, "draws": len(g), "failed_fits": len(g) - len(ok),
               "share_inside_all_limits": float(g.inside.mean())}
        for m in ("intercept", "slope", "oe", "ece", "auc", "brier"):
            row[m + "_median"] = float(ok[m].median())
            row[m + "_p05"], row[m + "_p95"] = (float(v) for v in ok[m].quantile([0.05, 0.95]))
        out.append(row)
    s = pd.DataFrame(out)
    s["median_inside_limits"] = ((s.slope_median.between(*SLOPE_RANGE))
                                 & (s.intercept_median.abs() <= INTERCEPT_ABS_MAX)
                                 & (s.oe_median.between(*OE_RANGE)) & (s.ece_median <= ECE_MAX))
    return s


def smallest_n(summary):
    """Smallest N whose MEDIAN is inside all four limits, per tier and method (None if no N does)."""
    out = {}
    for (tier, method), g in summary[summary.method != "before"].groupby(["tier", "method"], sort=False):
        ok = g[g.median_inside_limits].sort_values("N")
        out[(tier, method)] = int(ok.N.iloc[0]) if len(ok) else None
    return out


# ---------------------------------------------------------------------------
# 3. Outputs
# ---------------------------------------------------------------------------
def summary_markdown(summary, first, n_draws):
    L = ["Local recalibration, simulated: %d random clinics per N; each refits on N local patients "
         "photographed with the cheap camera and is scored on every other patient in the cohort. "
         "Median (90%% range, 5th to 95th percentile). Limits: |intercept| <= %.1f, O/E %.1f to %.1f, "
         "ECE <= %.2f, slope %.1f to %.1f." % ((n_draws, INTERCEPT_ABS_MAX) + OE_RANGE + (ECE_MAX,) + SLOPE_RANGE),
         "",
         "| Tier | N | Method | Intercept | Slope | O/E | ECE | Clinics inside all limits |",
         "|---|---|---|---|---|---|---|---|"]
    for r in summary.itertuples():
        L.append("| %s | %d | %s | %+.2f (%+.2f to %+.2f) | %.2f (%.2f to %.2f) | %.2f (%.2f to %.2f) | "
                 "%.3f (%.3f to %.3f) | %.0f%% |"
                 % (r.tier, r.N, r.method, r.intercept_median, r.intercept_p05, r.intercept_p95,
                    r.slope_median, r.slope_p05, r.slope_p95, r.oe_median, r.oe_p05, r.oe_p95,
                    r.ece_median, r.ece_p05, r.ece_p95, 100 * r.share_inside_all_limits))
    L.append("")
    for (tier, method), n_local in first.items():
        L.append("- %s, %s: %s" % (tier, method, "smallest N with the median inside all limits = %d" % n_local
                                   if n_local else "no N tested brings the median inside all limits"))
    return "\n".join(L)


def figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from report_figures import BAND, INK, MUTED, SERIES, SURFACE, style_axes

    metrics = [("intercept", "Calibration intercept", (-INTERCEPT_ABS_MAX, INTERCEPT_ABS_MAX)),
               ("oe", "Observed / expected", OE_RANGE), ("ece", "ECE (10 bins)", (0, ECE_MAX))]
    fig, ax = plt.subplots(len(metrics), len(SIM_TIERS), figsize=(10, 10), sharex=True, sharey="row",
                           facecolor=SURFACE)
    styles = {"intercept": (SERIES[0], "o", -0.04), "intercept+slope": (SERIES[1], "s", 0.04)}
    labels = {"intercept": "refit intercept only", "intercept+slope": "refit intercept and slope"}
    for j, tier in enumerate(SIM_TIERS):
        for i, (m, name, band) in enumerate(metrics):
            a = ax[i, j]
            style_axes(a)
            a.axhspan(*band, color=BAND, zorder=0, lw=0)
            before = summary[(summary.tier == tier) & (summary.method == "before")]
            a.plot(before.N, before[m + "_median"], color=MUTED, ls="--", lw=1.5, zorder=2,
                   label="no correction (same patients scored)")
            for method, (col, mk, dx) in styles.items():
                g = summary[(summary.tier == tier) & (summary.method == method)]
                x = g.N.to_numpy() * np.exp(dx)
                a.vlines(x, g[m + "_p05"], g[m + "_p95"], color=col, lw=2, zorder=3)
                a.plot(x, g[m + "_median"], color=col, marker=mk, ms=8, lw=2, zorder=4,
                       markeredgecolor=SURFACE, markeredgewidth=1.5, label=labels[method])
            a.set_xscale("log")
            a.set_xticks(LOCAL_NS)
            a.set_xticklabels([str(v) for v in LOCAL_NS])
            a.minorticks_off()
            if j == 0:
                a.set_ylabel(name, color=INK, fontsize=11)
            if i == 0:
                a.set_title("%s tier" % tier.capitalize(), color=INK, fontsize=13, loc="left")
            if i == len(metrics) - 1:
                a.set_xlabel("Local labelled patients used to refit (N, log scale)", color=INK, fontsize=11)
    ax[0, 0].text(0.60, 0.04, "shaded: pre-set limits", transform=ax[0, 0].transAxes, color=MUTED, fontsize=9)
    h, lab = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=10, labelcolor=INK)
    fig.suptitle("How many local photos fix the drift? Median and 90% range over simulated clinics",
                 color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=N_DRAWS)
    a = ap.parse_args()
    if a.draws < 200:
        raise SystemExit("--draws must be at least 200")
    from sources import RealSource
    t0 = time.time()
    src = RealSource()
    emb = load_patient_embeddings(src.patients, TIERS)
    res = oof_predictions(src.patients, emb, src.dup_groups, SEED, log=lambda s: None)
    worst = audit_check(res, RES / "metrics_by_tier.csv", TIERS)
    print("rebuilt predictions: largest difference from metrics_by_tier.csv = %.2g" % worst)
    if worst > CHECK_TOL:
        raise SystemExit("rebuilt predictions do not match the audit; stopping")
    assert np.array_equal(res["groups"], group_ids(src.patients, src.dup_groups))
    predictions_frame(src.patients, res, TIERS).to_csv(RES / "oof_predictions_by_tier.csv", index=False,
                                                      float_format="%.6f")

    logits = {t: logit(res["pb"][t]) for t in SIM_TIERS}
    draws = simulate(res["y"], res["groups"], logits, n_draws=a.draws)
    draws.to_csv(RES / "recalibration_draws.csv", index=False, float_format="%.5f")
    summary = summarise(draws)
    summary.to_csv(RES / "recalibration_summary.csv", index=False, float_format="%.5f")
    first = smallest_n(summary)
    md = summary_markdown(summary, first, a.draws)
    (RES / "recalibration_table.md").write_text(md + "\n")
    figure(summary, RES / "fig3_recalibration.png")
    print(md)
    print("done in %.0fs" % (time.time() - t0))
    return 0


if __name__ == "__main__":
    sys.exit(main())

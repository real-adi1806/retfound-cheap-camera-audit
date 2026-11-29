"""
Figures for RESULTS.md, drawn from files the audit and recalibration.py wrote:

  results/fig1_calibration_curves.png   observed vs predicted, 10 equal-width bins,
                                        clean, moderate and severe on one plot
  results/fig2_intercept_oe_by_tier.png calibration intercept and O/E by tier,
                                        95% bootstrap intervals, pre-set limits shaded

Run recalibration.py first: it writes results/oof_predictions_by_tier.csv.

USAGE
    .venv/bin/python report_figures.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from audit_retfound_degradation import INTERCEPT_ABS_MAX, OE_RANGE
from calib import ECE_BINS
from camera import TIERS

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

# Reference data-viz palette: first three categorical slots (validated all-pairs,
# light surface), neutral ink, and a neutral band for "inside the pre-set limits".
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#8a8984"
GRID = "#e4e3df"
BAND = "#e9e8e3"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")
MARKERS = ("o", "s", "D")
MIN_BIN_N = 20              # bins with fewer patients are not drawn: too noisy to read


def style_axes(a):
    a.set_facecolor(SURFACE)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        a.spines[s].set_color(MUTED)
    a.tick_params(colors=INK2, labelsize=10)
    a.grid(True, color=GRID, lw=0.8, zorder=0)
    a.set_axisbelow(True)


def binned(y, p, bins=ECE_BINS):
    """Per equal-width bin: mean predicted, observed fraction, count (same bins as the ECE)."""
    idx = np.minimum((p * bins).astype(int), bins - 1)
    rows = [(p[idx == b].mean(), y[idx == b].mean(), int((idx == b).sum())) for b in range(bins) if (idx == b).any()]
    return pd.DataFrame(rows, columns=["pred", "obs", "n"])


def fig_calibration(pred, metrics, path, tiers=("clean", "moderate", "severe")):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    y = pred.label.to_numpy()
    B = metrics[(metrics.model == "B_age_sex_image_score") & (metrics.factor == "all")].set_index("condition")
    fig, (a, h) = plt.subplots(2, 1, figsize=(8, 9.5), gridspec_kw={"height_ratios": [4, 1.2]}, sharex=True,
                               facecolor=SURFACE)
    for ax in (a, h):
        style_axes(ax)
    a.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=1.2, zorder=1)
    for k, t in enumerate(tiers):
        p = pred["p_B_%s" % t].to_numpy()
        b = binned(y, p)
        keep = b[b.n >= MIN_BIN_N]
        r = B.loc[t]
        a.plot(keep.pred, keep.obs, color=SERIES[k], marker=MARKERS[k], ms=8, lw=2, zorder=3,
               markeredgecolor=SURFACE, markeredgewidth=1.5,
               label="%s  (intercept %+.2f, ECE %.3f)" % (t, r.intercept, r.ece))
        h.step(np.arange(ECE_BINS + 1) / ECE_BINS,
               np.append(np.bincount(np.minimum((p * ECE_BINS).astype(int), ECE_BINS - 1),
                                     minlength=ECE_BINS), 0),
               where="post", color=SERIES[k], lw=2)
    a.set_xlim(0, 1)
    a.set_ylim(0, 1)
    a.set_ylabel("Observed share with CIMT >= 0.9 mm", color=INK, fontsize=11)
    a.legend(loc="upper left", frameon=False, fontsize=10, labelcolor=INK, title="Image tier",
             title_fontsize=10)
    a.set_title("Below the dashed diagonal, the model over-predicts.\nWorse photos push predicted risk up.",
                color=INK2, fontsize=11, loc="left")
    h.set_ylabel("Patients\nper bin", color=INK, fontsize=10)
    h.set_xlabel("Predicted probability (10 equal-width bins)", color=INK, fontsize=11)
    fig.suptitle("Calibration of frozen RETFound + age + sex, trained on clean photos",
                 color=INK, fontsize=13, x=0.02, ha="left")
    fig.text(0.02, 0.005, "Dashed line: perfect calibration. n = %d patients, pooled out-of-fold. "
             "Bins with fewer than %d patients are not drawn."
             % (len(y), MIN_BIN_N), color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def fig_intercept_oe(metrics, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = metrics[(metrics.model == "B_age_sex_image_score") & (metrics.factor == "all")].set_index("condition")
    B = B.loc[TIERS]
    x = np.arange(len(TIERS))
    panels = [("intercept", "Calibration intercept", (-INTERCEPT_ABS_MAX, INTERCEPT_ABS_MAX), 0.0, "%+.2f"),
              ("oe", "Observed / expected (O/E)", OE_RANGE, 1.0, "%.2f")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), facecolor=SURFACE)
    for a, (m, name, band, ideal, fmt) in zip(ax, panels):
        style_axes(a)
        a.axhspan(*band, color=BAND, lw=0, zorder=0)
        a.axhline(ideal, color=MUTED, lw=1, ls="--", zorder=1)
        a.vlines(x, B[m + "_lo"], B[m + "_hi"], color=SERIES[0], lw=2, zorder=2)
        a.plot(x, B[m], color=SERIES[0], marker="o", ms=8, lw=2, zorder=3,
               markeredgecolor=SURFACE, markeredgewidth=1.5)
        for xi, v in zip(x, B[m]):
            a.annotate(fmt % v, (xi, v), xytext=(8, 9), textcoords="offset points", va="bottom",
                       color=INK2, fontsize=9, bbox=dict(boxstyle="square,pad=0.1", fc=SURFACE, ec="none"))
        a.set_xticks(x)
        a.set_xticklabels(TIERS)
        a.set_xlim(-0.4, len(TIERS) - 0.4)
        a.set_title(name, color=INK, fontsize=12, loc="left")
        a.set_xlabel("Simulated camera tier", color=INK, fontsize=11)
        a.text(0.02, 0.04 if m == "intercept" else 0.92, "shaded: pre-set limit (%s to %s)" % (fmt % band[0],
               fmt % band[1]), transform=a.transAxes, color=INK2, fontsize=9)
    ax[0].set_ylim(-1.1, 0.4)
    ax[1].set_ylim(0.75, 1.25)
    fig.suptitle("Calibration drifts as the camera gets worse (point estimate, 95% bootstrap interval)",
                 color=INK, fontsize=13, x=0.02, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def main():
    pred = pd.read_csv(RES / "oof_predictions_by_tier.csv")
    metrics = pd.read_csv(RES / "metrics_by_tier.csv")
    fig_calibration(pred, metrics, RES / "fig1_calibration_curves.png")
    fig_intercept_oe(metrics, RES / "fig2_intercept_oe_by_tier.png")
    print("wrote fig1_calibration_curves.png and fig2_intercept_oe_by_tier.png in", RES)


if __name__ == "__main__":
    main()

"""Model B (fix 1) and the fast metric fits. Each test checks a property, and the
age-and-sex test also shows the old joint-penalty fit fails the same check."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calib  # noqa: E402
import crossfit  # noqa: E402

# numpy 2.2 on Apple Accelerate raises spurious "encountered in matmul" warnings
# while returning exact results (checked 31 Oct against a pure Python product,
# max difference 1e-15). Silence only those, so real warnings still show.
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")


@pytest.fixture(scope="module")
def cohort():
    """Age and sex matter a lot; a latent z leaks weakly into 64 embedding dims."""
    rng = np.random.default_rng(3)
    n, d = 600, 64
    age = rng.uniform(20, 80, n)
    sex = rng.integers(0, 2, n).astype(float)
    z = rng.normal(0, 1, n)
    y = (rng.random(n) < expit(-0.3 + 0.08 * (age - 50) + 0.9 * sex + 0.8 * z)).astype(int)
    E = np.outer(z, rng.normal(0, 1, d)) * 0.3 + rng.normal(0, 1, (n, d))
    pats = pd.DataFrame({"patient_id": ["P%04d" % i for i in range(n)], "age": age, "sex": sex, "label": y})
    return pats, E


def score_equations(X, y, params):
    """Gradient of the UNPENALISED log likelihood, per column, scaled by n."""
    Xc = np.column_stack([np.ones(len(y)), X])
    return Xc.T @ (y - expit(Xc @ params)) / len(y)


def test_second_stage_age_and_sex_are_unpenalised(cohort):
    pats, E = cohort
    clin, y = pats[["age", "sex"]].to_numpy(float), pats.label.to_numpy()
    fm = crossfit.fit_fold(clin, E, y, pats.patient_id.to_numpy(), seed=11)
    g = score_equations(fm["design_b"], y, fm["B"].params)
    # Maximum likelihood: every score equation, age and sex included, is zero.
    assert np.max(np.abs(g)) < 1e-6, g
    # The old design (age, sex and embedding standardised and L2-penalised together)
    # leaves age and sex off their likelihood optimum. Showing that here proves the
    # check above can fail.
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X_old = StandardScaler().fit_transform(np.hstack([clin, E]))
    old = LogisticRegression(C=1e-3, max_iter=5000).fit(X_old, y)
    p_old = expit(old.intercept_[0] + X_old @ old.coef_[0])
    g_old = X_old[:, :2].T @ (y - p_old) / len(y)           # age, sex columns of the full model
    assert np.max(np.abs(g_old)) > 1e-2


def test_second_stage_uses_cross_fitted_not_in_sample_scores(cohort):
    pats, E = cohort
    clin, y = pats[["age", "sex"]].to_numpy(float), pats.label.to_numpy()
    fm = crossfit.fit_fold(clin, E, y, pats.patient_id.to_numpy(), seed=11)
    d = fm["design_b"]
    assert d.shape == (len(y), 3)
    assert np.array_equal(d[:, :2], clin)                       # age and sex enter raw, unshrunk
    assert np.array_equal(d[:, 2], fm["image"]["oof"])
    in_sample = fm["image"]["score"](E)
    assert not np.allclose(d[:, 2], in_sample)
    # In-sample scores are over-fitted: they separate the training labels better.
    assert calib.auc(y, in_sample) > calib.auc(y, d[:, 2])


def test_degraded_conditions_never_enter_fitting(cohort):
    pats, E = cohort
    rng = np.random.default_rng(5)
    r1 = crossfit.oof_predictions(pats, {"clean": E, "bad": rng.normal(size=E.shape)}, [], seed=1, log=lambda s: None)
    r2 = crossfit.oof_predictions(pats, {"clean": E, "bad": rng.normal(size=E.shape)}, [], seed=1, log=lambda s: None)
    assert np.array_equal(r1["pa"], r2["pa"])
    assert np.array_equal(r1["pb"]["clean"], r2["pb"]["clean"])
    assert not np.array_equal(r1["pb"]["bad"], r2["pb"]["bad"])
    assert not np.isnan(r1["pb"]["clean"]).any() and (r1["fold_of"] >= 0).all()


def test_image_score_or_is_reported_per_sd(cohort):
    pats, E = cohort
    res = crossfit.oof_predictions(pats, {"clean": E}, [], seed=1, log=lambda s: None)
    o = crossfit.image_score_or(res)
    assert o["or_lo"] < o["or_per_sd"] < o["or_hi"] and o["n"] == len(pats)
    assert o["or_per_sd"] > 1          # the latent really drives the label here


# ---------------------------------------------------------------------------
# Fast metric fits against statsmodels and sklearn
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def miscal():
    rng = np.random.default_rng(9)
    lg = rng.normal(0, 1.2, 4000)
    y = (rng.random(lg.size) < expit(0.3 + 0.7 * lg)).astype(int)
    return y, expit(lg)


def test_fast_intercept_and_slope_match_statsmodels(miscal):
    import statsmodels.api as sm
    y, p = miscal
    lp = calib.logit(p)
    ref_int = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    ref_slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    assert calib.calibration_intercept(y, p) == pytest.approx(ref_int, abs=1e-7)
    assert calib.calibration_slope(y, p) == pytest.approx(ref_slope, abs=1e-7)


def test_fast_auc_matches_sklearn_including_ties(miscal):
    from sklearn.metrics import roc_auc_score
    y, p = miscal
    pr = np.round(p, 2)                    # force many ties
    assert calib.auc(y, pr) == pytest.approx(roc_auc_score(y, pr), abs=1e-12)


def test_slope_is_nan_for_a_constant_predictor():
    y = np.array([0, 1, 0, 1, 1])
    assert np.isnan(calib.calibration_slope(y, np.full(5, 0.6)))


def test_bootstrap_resamples_duplicate_pairs_as_one_unit(monkeypatch):
    y = np.array([0, 1] * 50)
    groups = np.array(["g%d" % i for i in range(100)])
    groups[1] = groups[0]                                          # rows 0 and 1 are one unit
    p = np.linspace(0.05, 0.95, 100)
    seen = []
    orig = calib.all_metrics

    def spy(yb, pb):
        seen.append((np.sum(pb == p[0]), np.sum(pb == p[1])))
        return orig(yb, pb)
    monkeypatch.setattr(calib, "all_metrics", spy)
    calib.bootstrap_metrics(y, {"k": p}, groups, 200, seed=0)
    assert len(seen) == 200 and all(a == b for a, b in seen)
    assert any(a > 0 for a, _ in seen) and any(a == 0 for a, _ in seen)

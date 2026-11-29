"""Known-answer tests for the audit. Each one has a value we can derive by hand or by construction."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import audit_retfound_degradation as A  # noqa: E402
import calib  # noqa: E402
import camera  # noqa: E402
import crossfit  # noqa: E402
import sources  # noqa: E402

# Spurious Apple Accelerate matmul warnings, results exact; see test_crossfit.py.
pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


@pytest.fixture(scope="module")
def calibrated():
    # Large n so sampling error is far below the tolerances asserted.
    rng = np.random.default_rng(0)
    logit = rng.normal(0, 1.5, 300_000)
    y = (rng.random(logit.size) < sigmoid(logit)).astype(int)
    return y, logit


def test_calibrated_data_gives_slope_one_intercept_zero_oe_one_small_ece(calibrated):
    y, lg = calibrated
    p = sigmoid(lg)
    assert calib.calibration_slope(y, p) == pytest.approx(1.0, abs=0.03)
    assert calib.calibration_intercept(y, p) == pytest.approx(0.0, abs=0.02)
    assert y.sum() / p.sum() == pytest.approx(1.0, abs=0.01)
    assert calib.ece_equal_width(y, p) < 0.01


def test_doubled_logits_give_slope_one_half(calibrated):
    y, lg = calibrated
    assert calib.calibration_slope(y, sigmoid(2 * lg)) == pytest.approx(0.5, abs=0.03)


def test_logits_shifted_up_half_give_intercept_minus_half(calibrated):
    y, lg = calibrated
    assert calib.calibration_intercept(y, sigmoid(lg + 0.5)) == pytest.approx(-0.5, abs=0.03)


def test_ece_hand_computed():
    # bin 1 (0.1 to 0.2): mean p .15, observed .5, gap .35, weight .5
    # bin 8 (0.8 to 0.9): mean p .85, observed 1.0, gap .15, weight .5
    # ECE = .5*.35 + .5*.15 = .25
    p = np.array([0.15, 0.15, 0.85, 0.85])
    y = np.array([0, 1, 1, 1])
    assert calib.ece_equal_width(y, p) == pytest.approx(0.25)


def test_ece_puts_p_equal_one_in_top_bin():
    assert calib.ece_equal_width(np.array([1, 1]), np.array([1.0, 1.0])) == pytest.approx(0.0)


def synth_image():
    return sources.SyntheticSource(n=10).image("S0003", "L")


def test_clean_tier_is_exact_identity():
    img = synth_image()
    out = camera.degrade(img, "S0003", "L", "clean")
    assert out.dtype == img.dtype and np.array_equal(out, img)


def test_degradation_is_deterministic_and_seed_dependent():
    img = synth_image()
    a = camera.degrade(img, "S0003", "L", "severe")
    b = camera.degrade(img, "S0003", "L", "severe")
    assert np.array_equal(a, b)
    assert not np.array_equal(a, camera.degrade(img, "S0004", "L", "severe"))   # different patient, different draw
    assert not np.array_equal(a, camera.degrade(img, "S0003", "R", "severe"))   # different eye


def test_psnr_falls_monotonically_across_tiers():
    img = synth_image()
    v = [camera.psnr(img, camera.degrade(img, "S0003", "L", t)) for t in camera.TIERS[1:]]
    assert all(x > y for x, y in zip(v, v[1:])), v


def test_duplicate_pair_shares_a_cv_group():
    src = sources.SyntheticSource(n=50)
    g = crossfit.group_ids(src.patients, src.dup_groups)
    i, j = [src.patients.index[src.patients.patient_id == p][0] for p in src.dup_groups[0]]
    assert g[i] == g[j]
    assert len(set(g)) == len(g) - 1


def test_duplicates_never_split_across_folds():
    from sklearn.model_selection import StratifiedGroupKFold
    src = sources.SyntheticSource(n=200)
    g = crossfit.group_ids(src.patients, src.dup_groups)
    ids = list(src.patients.patient_id)
    a, b = [ids.index(p) for p in src.dup_groups[0]]
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=1).split(np.zeros(200), src.patients.label, g):
        assert (a in te) == (b in te)


def test_flags_fire_on_bad_calibration():
    row = {"slope": 0.5, "intercept": 0.4, "oe": 1.5, "ece": 0.2, "auc": 0.7}
    assert set(A.flags_for(row, 0.8)) == {"slope", "intercept", "O/E", "ECE", "AUC<A"}
    ok = {"slope": 1.0, "intercept": 0.0, "oe": 1.0, "ece": 0.01, "auc": 0.9}
    assert A.flags_for(ok, 0.8) == []


def fake_table(bad):
    """Metrics rows for every tier and single-factor condition. `bad` maps a
    condition to an ECE above the flag; everything else is well calibrated."""
    import pandas as pd
    rows = [{"condition": "clean", "factor": "all", "level": "clean", "model": "A_age_sex"}]
    conds = camera.TIERS + camera.ablation_conditions(["moderate", "severe"])
    for c in conds:
        f, lv = A.describe(c)
        rows.append({"condition": c, "factor": f, "level": lv, "model": "B_age_sex_image_score"})
    df = pd.DataFrame(rows)
    for m, v in {"auc": 0.85, "slope": 1.0, "intercept": 0.0, "oe": 1.0, "ece": 0.01, "brier": 0.15}.items():
        df[m], df[m + "_lo"], df[m + "_hi"] = v, v, v
    df.loc[df.model == "A_age_sex", "auc"] = 0.80
    for c, e in bad.items():
        df.loc[(df.condition == c) & (df.model != "A_age_sex"), "ece"] = e
    return df


def test_ablation_verdict_names_the_factor_that_breaks_first():
    md = A.ablation_markdown(fake_table({"noise@severe": 0.2, "blur@moderate": 0.08, "blur@severe": 0.1}),
                             "b", ["moderate", "severe"])
    assert "breaks calibration first is blur" in md and "at the moderate level" in md
    assert "Never flagged at the levels tested: optics, resolution, jpeg." in md


def test_ablation_verdict_lists_ties_by_ece_instead_of_picking_one():
    md = A.ablation_markdown(fake_table({"jpeg@moderate": 0.07, "optics@moderate": 0.12}), "b", ["moderate", "severe"])
    assert "Several factors" in md and md.index("optics (ECE 0.120)") < md.index("jpeg (ECE 0.070)")


def test_ablation_verdict_refuses_when_clean_is_already_flagged():
    md = A.ablation_markdown(fake_table({"clean": 0.09, "blur@moderate": 0.2}), "b", ["moderate", "severe"])
    assert "already flagged on clean" in md and "first is" not in md

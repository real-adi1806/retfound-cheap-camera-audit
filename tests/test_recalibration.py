"""Local recalibration simulation: known-answer fits, disjoint local and rest
sets with duplicate pairs kept together, and paired draws across tiers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import calib  # noqa: E402
import recalibration as R  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul:RuntimeWarning")


@pytest.fixture(scope="module")
def big():
    rng = np.random.default_rng(1)
    lp = rng.normal(0.8, 1.5, 200_000)
    y = (rng.random(lp.size) < expit(lp)).astype(float)
    return y, lp


def test_intercept_refit_recovers_a_known_shift(big):
    y, lp = big
    a, b = R.fit_recalibration(y, lp + 0.7, "intercept")
    assert a == pytest.approx(-0.7, abs=0.02) and b == 1.0


def test_intercept_and_slope_refit_recovers_a_known_stretch(big):
    y, lp = big
    a, b = R.fit_recalibration(y, 2 * lp, "intercept+slope")
    assert b == pytest.approx(0.5, abs=0.02) and a == pytest.approx(0.0, abs=0.02)


def test_refit_matches_statsmodels():
    import statsmodels.api as sm
    rng = np.random.default_rng(2)
    lp = rng.normal(0, 1, 300)
    y = (rng.random(300) < expit(0.3 + 0.8 * lp)).astype(float)
    ref = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params
    assert np.allclose(R.fit_recalibration(y, lp, "intercept+slope"), ref, atol=1e-8)
    ref_a = sm.GLM(y, np.ones((300, 1)), offset=lp, family=sm.families.Binomial()).fit().params[0]
    assert R.fit_recalibration(y, lp, "intercept")[0] == pytest.approx(ref_a, abs=1e-8)


def test_one_class_sample_gives_nan_not_a_number_that_looks_real():
    assert np.isnan(R.fit_recalibration(np.ones(25), np.linspace(-1, 1, 25), "intercept")[0])


def test_local_draw_keeps_duplicate_pairs_together_and_counts_groups():
    groups = np.array(["a", "b", "b", "c", "d", "e", "e", "f"])     # two duplicate pairs
    members = R.group_members(groups)
    rng = np.random.default_rng(0)
    for _ in range(200):
        loc = R.draw_local(members, 3, rng)
        assert len(set(groups[loc])) == 3
        for g in ("b", "e"):
            assert loc[groups == g].all() or not loc[groups == g].any()


def test_simulation_is_paired_disjoint_and_fixes_a_pure_shift():
    rng = np.random.default_rng(3)
    n = 3000
    lp_true = rng.normal(0.9, 1.4, n)
    y = (rng.random(n) < expit(lp_true)).astype(int)
    groups = np.array(["g%d" % i for i in range(n)])
    groups[1] = groups[0]
    logits = {"severe": lp_true + 0.7, "extreme": lp_true + 0.9}     # the camera only shifts the logit
    d = R.simulate(y, groups, logits, ns=(400,), n_draws=40, seed=0)
    for _, g in d.groupby("draw"):                                   # same local patients for every tier and method
        assert g.n_local_patients.nunique() == 1 and g.local_events.nunique() == 1
    assert (d.n_local_patients + d.n_rest == n).all()
    s = R.summarise(d).set_index(["tier", "method"])
    for tier, shift in (("severe", -0.7), ("extreme", -0.9)):
        assert s.loc[(tier, "before"), "intercept_median"] == pytest.approx(shift, abs=0.08)
        assert abs(s.loc[(tier, "intercept"), "intercept_median"]) < 0.06
        assert s.loc[(tier, "intercept"), "ece_median"] < s.loc[(tier, "before"), "ece_median"]
    first = R.smallest_n(R.summarise(d))
    assert first[("severe", "intercept")] == 400


def test_before_rows_are_the_uncorrected_model_on_the_rest():
    rng = np.random.default_rng(4)
    n = 500
    lp = rng.normal(0.5, 1, n)
    y = (rng.random(n) < expit(lp)).astype(int)
    d = R.simulate(y, np.arange(n).astype(str), {"severe": lp}, ns=(50,), n_draws=1, seed=9)
    before = d[d.method == "before"].iloc[0]
    loc = R.draw_local(R.group_members(np.arange(n).astype(str)), 50, np.random.default_rng(9))
    want = calib.all_metrics(y[~loc], expit(lp[~loc]))
    assert before.ece == pytest.approx(want["ece"]) and before.intercept == pytest.approx(want["intercept"])


def test_cache_loader_refuses_a_manifest_for_other_patients(tmp_path):
    pats = pd.DataFrame({"patient_id": ["1", "2"]})
    np.save(tmp_path / "emb_clean.npy", np.zeros((4, 3)))
    (tmp_path / "emb_clean.json").write_text(json.dumps({"ids_sha": "not-these", "condition": "clean",
                                                         "camera": R.CAMERA_VERSION}))
    with pytest.raises(RuntimeError, match="manifest mismatch"):
        R.load_patient_embeddings(pats, ["clean"], tmp_path)

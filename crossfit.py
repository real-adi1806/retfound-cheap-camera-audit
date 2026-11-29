"""
Cross-validated models. Everything is fitted on CLEAN images of the outer
training fold only; held-out patients are then scored at every condition.

  A  age + sex, unpenalised logistic regression. Uses no image.
  B  age + sex + IMAGE SCORE, unpenalised logistic regression, where the image
     score is the logit from an L2 logistic regression on the embedding ALONE.

Why two stages: penalising age, sex and 1,024 embedding dimensions together
shrinks age and sex along with the image, so B could lose to A by construction.
Here only the embedding is shrunk; age and sex enter at full maximum likelihood.

Why cross-fitting: the second stage must learn how much to trust the image score
from scores the embedding model did NOT fit, or it learns an over-confident
weight. So training rows get out-of-fold scores from an inner split, and test
rows (every condition) get scores from the embedding model refit on the whole
outer training fold.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler

N_FOLDS = 5
N_INNER = 5
CS = np.logspace(-5, 0, 11)    # L2 strength grid for the embedding model, chosen by inner log loss
LR_MAX_ITER = 5000


def group_ids(patients, dup_groups):
    g = patients.patient_id.copy()
    for grp in dup_groups:
        g[g.isin(grp)] = grp[0]
    return g.to_numpy()


def fit_unpenalised(X, y):
    """Plain maximum likelihood logistic regression (statsmodels GLM, IRLS).
    Returns the fitted result; params[0] is the intercept."""
    import statsmodels.api as sm
    return sm.GLM(y, sm.add_constant(np.asarray(X, float), has_constant="add"),
                  family=sm.families.Binomial()).fit()


def predict_unpenalised(params, X):
    return expit(params[0] + np.asarray(X, float) @ params[1:])


def _log_loss(y, z):
    p = np.clip(expit(z), 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_image_score(E, y, groups, seed):
    """Embedding-only L2 logistic regression, scaling and C chosen inside the
    training rows given. Returns the chosen C, the inner out-of-fold scores for
    these rows at that C, a scorer for new rows, and the C grid's log losses."""
    inner = list(StratifiedGroupKFold(N_INNER, shuffle=True, random_state=seed).split(E, y, groups))
    oof = np.full((len(CS), len(y)), np.nan)
    for a, b in inner:
        sc = StandardScaler().fit(E[a])                  # scaler sees inner-train rows only
        Ea, Eb = sc.transform(E[a]), sc.transform(E[b])
        m = LogisticRegression(C=CS[0], max_iter=LR_MAX_ITER, warm_start=True)
        for i, c in enumerate(CS):                       # warm start along the path, small C first
            m.set_params(C=c).fit(Ea, y[a])
            oof[i, b] = m.decision_function(Eb)
    losses = np.array([_log_loss(y, o) for o in oof])
    best = int(np.argmin(losses))
    sc = StandardScaler().fit(E)
    full = LogisticRegression(C=CS[best], max_iter=LR_MAX_ITER).fit(sc.transform(E), y)
    return {"C": float(CS[best]), "C_at_grid_edge": best in (0, len(CS) - 1),
            "oof": oof[best], "score": lambda En: full.decision_function(sc.transform(En)),
            "losses": losses}


def fit_fold(clin_tr, emb_tr, y_tr, groups_tr, seed):
    """Both models for one outer training fold. Nothing here sees a test row."""
    a = fit_unpenalised(clin_tr, y_tr)
    im = fit_image_score(emb_tr, y_tr, groups_tr, seed)
    design_b = np.column_stack([clin_tr, im["oof"]])
    b = fit_unpenalised(design_b, y_tr)
    return {"A": a, "B": b, "image": im, "design_b": design_b}


def oof_predictions(patients, emb, dup_groups, seed, log=print):
    """Pooled out-of-fold predictions. `emb` maps condition -> patient-level
    embedding matrix and must contain 'clean'. Returns a dict with y, groups,
    pa (Model A), pb (condition -> Model B), the clean test image scores, the
    outer fold of each row, and a per-fold log."""
    y = patients.label.to_numpy()
    clin = patients[["age", "sex"]].to_numpy(float)
    groups = group_ids(patients, dup_groups)
    n = len(y)
    pa = np.full(n, np.nan)
    pb = {c: np.full(n, np.nan) for c in emb}
    clean_score = np.full(n, np.nan)
    fold_of = np.full(n, -1)
    rows = []
    outer = StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=seed)
    for f, (tr, te) in enumerate(outer.split(clin, y, groups)):
        fm = fit_fold(clin[tr], emb["clean"][tr], y[tr], groups[tr], seed + 1)
        pa[te] = predict_unpenalised(fm["A"].params, clin[te])
        for c, E in emb.items():
            s = fm["image"]["score"](E[te])
            pb[c][te] = predict_unpenalised(fm["B"].params, np.column_stack([clin[te], s]))
            if c == "clean":
                clean_score[te] = s
        fold_of[te] = f
        pB, sd_tr = fm["B"].params, float(np.std(fm["image"]["oof"]))
        rows.append({"fold": f + 1, "n_train": len(tr), "n_test": len(te), "C": fm["image"]["C"],
                     "C_at_grid_edge": fm["image"]["C_at_grid_edge"],
                     "sd_image_score_train_oof": sd_tr, "sd_image_score_test_clean": float(np.std(clean_score[te])),
                     "B_coef_age": pB[1], "B_coef_sex": pB[2], "B_coef_image": pB[3],
                     "B_or_per_sd_image_train": float(np.exp(pB[3] * sd_tr)),
                     "A_coef_age": fm["A"].params[1], "A_coef_sex": fm["A"].params[2]})
        log("  fold %d/%d: C = %.2g%s, image OR/SD (train) %.2f, score SD train %.2f vs clean test %.2f"
            % (f + 1, N_FOLDS, rows[-1]["C"], " (AT GRID EDGE)" if rows[-1]["C_at_grid_edge"] else "",
               rows[-1]["B_or_per_sd_image_train"], sd_tr, rows[-1]["sd_image_score_test_clean"]))
    return {"y": y, "groups": groups, "pa": pa, "pb": pb, "clean_score": clean_score,
            "fold_of": fold_of, "folds": pd.DataFrame(rows), "clin": clin}


def image_score_or(res):
    """Secondary output: odds ratio per SD of the out-of-fold image score, adjusted
    for age and sex, on clean images. Each fold's scores are z-scored within that
    test fold (label-free), so five separately fitted scales are not mixed."""
    z = res["clean_score"].copy()
    for f in np.unique(res["fold_of"]):
        m = res["fold_of"] == f
        z[m] = (z[m] - z[m].mean()) / z[m].std()
    r = fit_unpenalised(np.column_stack([res["clin"], z]), res["y"])
    lo, hi = r.conf_int()[3]
    return {"or_per_sd": float(np.exp(r.params[3])), "or_lo": float(np.exp(lo)), "or_hi": float(np.exp(hi)),
            "p_value": float(r.pvalues[3]), "n": int(len(z)),
            "note": "out-of-fold clean image score, z-scored within each test fold; Wald 95% CI; "
                    "adjusted for age and sex"}

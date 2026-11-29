"""
Second stage and reporting for finetune_retfound.py: the audit's unpenalised
age + sex + image-logit model per outer fold, the audit's metrics and bootstrap,
and a table set beside the frozen-encoder results.
"""

import json

import numpy as np
import pandas as pd

from calib import METRIC_NAMES, all_metrics, bootstrap_metrics
from camera import SEED
from crossfit import fit_unpenalised, group_ids, image_score_or, predict_unpenalised


def stack_and_score(patients, dup_groups, folds, logits, conditions):
    y = patients.label.to_numpy()
    clin = patients[["age", "sex"]].to_numpy(float)
    n = len(y)
    pa, pb = np.full(n, np.nan), {c: np.full(n, np.nan) for c in conditions}
    clean_score, fold_of, rows = np.full(n, np.nan), np.full(n, -1), []
    for k, (tr, te, val) in enumerate(folds):
        if k not in logits:
            continue
        A = fit_unpenalised(clin[tr], y[tr])
        B = fit_unpenalised(np.column_stack([clin[val], logits[k][("val", "clean")]]), y[val])
        pa[te] = predict_unpenalised(A.params, clin[te])
        for c in conditions:
            pb[c][te] = predict_unpenalised(B.params, np.column_stack([clin[te], logits[k][("test", c)]]))
        clean_score[te], fold_of[te] = logits[k][("test", "clean")], k
        rows.append({"fold": k + 1, "n_train": len(tr), "n_val": len(val), "n_test": len(te),
                     "B_coef_age": B.params[1], "B_coef_sex": B.params[2], "B_coef_image": B.params[3],
                     "A_coef_age": A.params[1], "A_coef_sex": A.params[2]})
    return {"y": y, "groups": group_ids(patients, dup_groups), "pa": pa, "pb": pb, "clean_score": clean_score,
            "fold_of": fold_of, "clin": clin, "folds": pd.DataFrame(rows)}


def metrics_frame(res, conditions, n_boot):
    m = res["fold_of"] >= 0
    y, groups = res["y"][m], res["groups"][m]
    preds = {"A": res["pa"][m], **{c: res["pb"][c][m] for c in conditions}}
    ci = bootstrap_metrics(y, preds, groups, n_boot, SEED + 2)
    rows = []
    for key in ["A"] + list(conditions):
        mm = all_metrics(y, preds[key])
        row = {"condition": "clean" if key == "A" else key, "model": "A_age_sex" if key == "A"
               else "FT_age_sex_finetuned_image_logit", "n": int(m.sum())}
        for k in METRIC_NAMES:
            row[k], (row[k + "_lo"], row[k + "_hi"]) = mm[k], ci[key][k]
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_markdown(df, frozen_csv, or_info):
    from audit_retfound_degradation import RULES_LINE, flags_for
    A = df[df.model == "A_age_sex"].iloc[0]
    fr = pd.read_csv(frozen_csv)
    fr = fr[(fr.model == "B_age_sex_image_score") & (fr.factor == "all")].set_index("condition")
    L = ["Fine-tuned RETFound (last blocks + head, clean photos only) + age + sex, China-Fundus-CIMT.", "",
         "Model A (age + sex) AUC %.4f." % A.auc, "", RULES_LINE, "",
         "| Tier | FT AUC (95% CI) | Frozen B AUC | FT slope | FT intercept | FT O/E | FT ECE | Frozen B intercept | "
         "Frozen B ECE | FT flags |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in df[df.model != "A_age_sex"].itertuples():
        f = fr.loc[r.condition] if r.condition in fr.index else None
        fl = flags_for(r._asdict(), A.auc)
        L.append("| %s | %.3f (%.3f to %.3f) | %s | %.2f | %+.2f | %.2f | %.3f | %s | %s | %s |"
                 % (r.condition, r.auc, r.auc_lo, r.auc_hi, "%.3f" % f.auc if f is not None else "n/a", r.slope,
                    r.intercept, r.oe, r.ece, "%+.2f" % f.intercept if f is not None else "n/a",
                    "%.3f" % f.ece if f is not None else "n/a", ", ".join(fl) or "none"))
    L += ["", "Image logit odds ratio per SD, adjusted for age and sex, clean: %.2f (95%% CI %.2f to %.2f)."
          % (or_info["or_per_sd"], or_info["or_lo"], or_info["or_hi"]),
          "Second stage fitted on each fold's inner validation patients; Model A on the whole training fold."]
    return "\n".join(L)


def write_results(src, folds, logits, conditions, res_dir, cfg, n_boot, frozen_csv):
    import torch
    pats = src.patients
    res = stack_and_score(pats, src.dup_groups, folds, logits, conditions)
    df = metrics_frame(res, conditions, n_boot)
    df.to_csv(res_dir / "metrics_by_tier_finetune.csv", index=False, float_format="%.5f")
    res["folds"].to_csv(res_dir / "fold_log_finetune.csv", index=False, float_format="%.5f")
    md = comparison_markdown(df, frozen_csv, image_score_or(res))
    (res_dir / "finetune_table.md").write_text(md + "\n")
    img = {c: np.full(len(pats), np.nan) for c in conditions}
    for k, (tr, te, val) in enumerate(folds):
        for c in conditions:
            img[c][te] = logits[k][("test", c)]
    pd.DataFrame({"patient_id": pats.patient_id, "fold": res["fold_of"] + 1, "label": res["y"], "p_A": res["pa"],
                  **{"p_FT_%s" % c: res["pb"][c] for c in conditions},
                  **{"image_logit_%s" % c: img[c] for c in conditions}}).to_csv(
        res_dir / "predictions_finetune.csv", index=False, float_format="%.6f")
    (res_dir / "manifest.json").write_text(json.dumps({"config": cfg, "conditions": conditions, "n_boot": n_boot,
                                                       "torch": torch.__version__}, indent=1) + "\n")
    print(md)

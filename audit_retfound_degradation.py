"""
RETFound degradation audit: does a frozen retinal foundation model keep its
CALIBRATION when fundus photos look like they came from a cheap camera?

WHAT THIS DOES
--------------
1. Degrades every China-Fundus-CIMT photograph through five tiers (clean, mild,
   moderate, severe, extreme) with a physically ordered camera model
   (camera.py), and through an ABLATION: each factor alone (optics, blur,
   resolution, noise, JPEG) at the value the combined tier of the same name uses.
2. Embeds each image with a FROZEN RETFound encoder. No fine-tuning.
3. Fits two models on CLEAN data only, inside each outer training fold
   (crossfit.py):
       A  age + sex                              (the reference line, uses no image)
       B  age + sex + cross-fitted image score   (unpenalised second stage)
   and scores each held-out fold at EVERY condition. That is the deployment
   story: the model was built with a good camera and is then used with a bad one.
4. Reports discrimination AND calibration per condition on pooled out-of-fold
   predictions (calib.py), with thresholds fixed in advance (COLLAPSE RULES).

WHAT IT IS NOT
--------------
CIMT is a carotid wall thickness measured by ultrasound. No patient was followed
up, so nothing here predicts a heart attack or a stroke. The degradation is a
MODEL of a cheap camera, not a measurement of one.

USAGE
    python audit_retfound_degradation.py --smoke        # synthetic, stub encoder, no downloads
    python audit_retfound_degradation.py --qa-only      # contact sheets + PSNR on the real images, no weights
    python audit_retfound_degradation.py --bench 200    # time N real images through RETFound, write nothing
    python audit_retfound_degradation.py                # the real run (needs the gated weights)
"""

import argparse
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from calib import ECE_BINS, METRIC_NAMES, all_metrics, bootstrap_metrics
from camera import (CAMERA_VERSION, FACTORS, SEED, TIER_PARAMS, TIERS, ablation_conditions,
                    condition_level, condition_params, degrade, psnr)
from crossfit import image_score_or, oof_predictions
from encoders import INPUT_SIZE, RESIZE_TO, RetFoundEncoder, StubEncoder
from sources import RealSource, SyntheticSource

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parent

N_BOOT = 1000

# Ablation levels for the real run. All four did not fit the 60 minute budget at
# the throughput measured on 31 Oct (see README), so the default is the middle two.
DEFAULT_ABLATION_LEVELS = ("moderate", "severe")

# ---------------------------------------------------------------------------
# COLLAPSE RULES. Chosen in advance for THIS audit. They are not universal
# standards and nothing in the literature says 0.05 is the line for ECE.
# ---------------------------------------------------------------------------
SLOPE_RANGE = (0.8, 1.2)
INTERCEPT_ABS_MAX = 0.2
OE_RANGE = (0.8, 1.2)
ECE_MAX = 0.05


def say(s=""):
    print(s, flush=True)


# ===========================================================================
# 1. EMBEDDING CACHE
# ===========================================================================
def embed_items(src, enc, cond, items, batch=32, label=None):
    """Degrade + preprocess on CPU threads while the encoder runs the previous
    batch: the next batch is submitted before the current one is embedded."""
    from concurrent.futures import ThreadPoolExecutor

    def prep(it):
        return enc.prepare(degrade(src.image(*it), it[0], it[1], cond))

    batches = [items[i:i + batch] for i in range(0, len(items), batch)]
    out, t0 = [], time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        nxt = [ex.submit(prep, it) for it in batches[0]] if batches else []
        for bi in range(len(batches)):
            cur = nxt
            if bi + 1 < len(batches):
                nxt = [ex.submit(prep, it) for it in batches[bi + 1]]
            out.append(enc.embed([f.result() for f in cur]))
            if label and bi % 40 == 0:
                done = (bi + 1) * batch
                say("  [%s] %d/%d images  %.0fs  (%.1f img/s)"
                    % (label, min(done, len(items)), len(items), time.time() - t0, done / (time.time() - t0)))
    return np.concatenate(out)


def extract_condition(src, enc, cond, cache_dir, batch=32):
    """Image-level embeddings, patient order x (L, R). Cached with a manifest so a
    rerun with identical settings skips the work."""
    pats = src.patients
    items = [(pid, eye) for pid in pats.patient_id for eye in ("L", "R")]
    manifest = {
        "source": src.name, "n_images": len(items),
        "ids_sha": hashlib.sha256(",".join(pats.patient_id).encode()).hexdigest()[:16],
        "condition": cond, "params": condition_params(cond), "camera": CAMERA_VERSION, "seed": SEED,
        "preprocess": "resize %d bicubic, centre crop %d, ImageNet mean/std" % (RESIZE_TO, INPUT_SIZE),
        "versions": {"numpy": np.__version__, "pil": Image.__version__},
        **enc.info}
    stem = "emb_%s" % cond.replace("@", "-")
    npy, mf = cache_dir / (stem + ".npy"), cache_dir / (stem + ".json")
    if npy.exists() and mf.exists() and json.loads(mf.read_text()) == json.loads(json.dumps(manifest)):
        say("  [%s] cached embeddings reused" % cond)
        return np.load(npy)
    emb = embed_items(src, enc, cond, items, batch, label=cond)
    np.save(npy, emb)
    mf.write_text(json.dumps(manifest, indent=1))
    return emb


# ===========================================================================
# 2. TABLES (metrics live in calib.py, models in crossfit.py)
# ===========================================================================
def describe(cond):
    """(factor, level) for a condition; a combined tier is factor 'all'."""
    return (cond.split("@")[0], condition_level(cond)) if "@" in cond else ("all", cond)


def metrics_table(res, n_boot, conditions):
    y = res["y"]
    preds = {"A": res["pa"], **{("B", c): res["pb"][c] for c in conditions}}
    say("  bootstrapping %d resamples over %d prediction sets ..." % (n_boot, len(preds)))
    t0 = time.time()
    ci = bootstrap_metrics(y, preds, res["groups"], n_boot, SEED + 2)
    say("  bootstrap took %.0fs" % (time.time() - t0))
    rows = []
    for c in conditions:
        factor, level = describe(c)
        # Model A uses no image, so it is listed once per combined tier only.
        keys = (("A_age_sex", "A"),) if factor == "all" else ()
        for model, key in keys + (("B_age_sex_image_score", ("B", c)),):
            mm = all_metrics(y, preds[key])
            row = {"condition": c, "factor": factor, "level": level, "model": model,
                   "n": len(y), "prevalence": float(y.mean())}
            for m in METRIC_NAMES:
                row[m] = mm[m]
                row[m + "_lo"], row[m + "_hi"] = ci[key][m]
            row["role"] = "reference line, no image" if key == "A" else "frozen encoder, trained on clean only"
            rows.append(row)
    return pd.DataFrame(rows)


def flags_for(row, auc_a):
    f = []
    if not SLOPE_RANGE[0] <= row["slope"] <= SLOPE_RANGE[1]:      # NaN slope is flagged too
        f.append("slope")
    if abs(row["intercept"]) > INTERCEPT_ABS_MAX:
        f.append("intercept")
    if not OE_RANGE[0] <= row["oe"] <= OE_RANGE[1]:
        f.append("O/E")
    if row["ece"] > ECE_MAX:
        f.append("ECE")
    if row["auc"] < auc_a:
        f.append("AUC<A")
    return f


CAL_FLAGS = {"slope", "intercept", "O/E", "ECE"}
RULES_LINE = ("Collapse flags, fixed in advance for this audit (NOT universal standards): slope outside %.1f to %.1f; "
              "absolute intercept above %.1f; O/E outside %.1f to %.1f; ECE (%d equal-width bins) above %.2f; "
              "Model B AUC below Model A AUC (point estimates). A flagged cell is marked with an asterisk."
              % (SLOPE_RANGE + (INTERCEPT_ABS_MAX,) + OE_RANGE + (ECE_BINS, ECE_MAX)))


def _cells(r, clean_auc, fl):
    def mark(val, key):
        return "%s%s" % (val, "*" if key in fl else "")
    return ["%.3f (%.3f to %.3f)%s" % (r.auc, r.auc_lo, r.auc_hi, "*" if "AUC<A" in fl else ""),
            "%+.3f" % (r.auc - clean_auc), mark("%.2f" % r.slope, "slope"),
            mark("%+.2f" % r.intercept, "intercept"), mark("%.2f" % r.oe, "O/E"),
            mark("%.3f" % r.ece, "ECE"), "%.4f" % r.brier, ", ".join(fl) if fl else "none"]


def collapse_markdown(df, banner, or_info, folds):
    A = df[df.model == "A_age_sex"].iloc[0]
    B = df[(df.model == "B_age_sex_image_score") & (df.factor == "all")].set_index("condition")
    c = B.loc["clean"]
    L = [banner, "",
         "Model A (age + sex) AUC %.4f, Brier %.4f; it uses no image, so it is one reference line for all tiers."
         % (A.auc, A.brier), "", RULES_LINE, "",
         "| Tier | AUC (95% CI) | AUC vs clean | AUC vs A | Slope | Intercept | O/E | ECE | Brier | Flags |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    first = None
    for t in TIERS:
        r = B.loc[t]
        fl = flags_for(r, A.auc)
        if first is None and CAL_FLAGS & set(fl):
            first = t
        cells = _cells(r, c.auc, fl)
        L.append("| %s | %s | %s | %+.3f | %s |" % (t, cells[0], cells[1], r.auc - A.auc, " | ".join(cells[2:])))
    L.append("")
    if first is None:
        L.append("Calibration never trips any pre-set flag at any tier in this audit.")
    elif first == TIERS[0]:
        L.append("Calibration is already flagged at the clean tier, so degradation did not create the problem; "
                 "compare the deltas above to see whether it gets worse.")
    else:
        L.append("The first tier where calibration trips a pre-set flag is %s (clean was within all four calibration limits)."
                 % first)
    L += ["",
          "Reading the clean row: the second stage is refit on clean images from the same cohort, so an intercept "
          "near 0 and O/E near 1 on clean images are expected by construction. They show the pipeline is sound; they "
          "are not evidence that RETFound is well calibrated. The finding is how the rows below clean move.",
          "",
          "Secondary output, clean images: the cross-fitted image score's odds ratio per SD, adjusted for age and sex, "
          "is %.2f (95%% CI %.2f to %.2f, p = %.2g, n = %d; %s)."
          % (or_info["or_per_sd"], or_info["or_lo"], or_info["or_hi"], or_info["p_value"], or_info["n"], or_info["note"]),
          "",
          "Embedding model L2 strength C chosen per outer fold: %s%s."
          % (", ".join("%.2g" % v for v in folds.C),
             " (at least one at the edge of the grid, so the grid may be too narrow)" if folds.C_at_grid_edge.any() else ""),
          "Bootstrap intervals are over patients (duplicate-image pairs counted once) on pooled out-of-fold "
          "predictions; they do not include model refitting variability."]
    return "\n".join(L)


def ablation_markdown(df, banner, levels):
    A = df[df.model == "A_age_sex"].iloc[0]
    Bm = df[df.model == "B_age_sex_image_score"].set_index("condition")
    clean = Bm.loc["clean"]
    L = [banner, "",
         "ONE PROBLEM AT A TIME. Each factor is applied ALONE at the parameter value the combined tier of the same "
         "name uses; everything else stays clean. Trained on clean images, as in the main table. The combined rows "
         "are repeated for comparison.", "",
         "Caution: alone, every factor acts on the native 512 px grid. Inside a combined tier, noise and JPEG act on "
         "the smaller sensor grid and are then enlarged, so the same photon count or JPEG quality does more damage "
         "there than it does alone.", "", RULES_LINE, "",
         "| Factor | Level | AUC (95% CI) | AUC vs clean | Slope | Intercept | O/E | ECE | Brier | Flags |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    order = sorted(levels, key=TIERS.index)
    first = {}
    for factor in list(FACTORS) + ["all"]:
        for lv in order:
            cond = lv if factor == "all" else "%s@%s" % (factor, lv)
            r = Bm.loc[cond]
            fl = flags_for(r, A.auc)
            if factor != "all" and factor not in first and CAL_FLAGS & set(fl):
                first[factor] = lv
            name = "all five (combined tier)" if factor == "all" else factor
            L.append("| %s | %s | %s |" % (name, lv, " | ".join(_cells(r, clean.auc, fl))))
    L.append("")
    if CAL_FLAGS & set(flags_for(clean, A.auc)):
        L.append("Calibration is already flagged on clean images, so no single factor can be said to break it.")
    elif not first:
        L.append("No single factor trips a calibration flag at the levels tested (%s)." % ", ".join(order))
    else:
        lowest = min(first.values(), key=TIERS.index)
        tied = sorted([f for f, lv in first.items() if lv == lowest],
                      key=lambda f: -Bm.loc["%s@%s" % (f, lowest)].ece)
        if len(tied) == 1:
            L.append("The single factor that breaks calibration first is %s: it trips a pre-set calibration flag at "
                     "the %s level, the lowest level at which any factor does." % (tied[0], lowest))
        else:
            L.append("Several factors trip a calibration flag at the %s level, the lowest tested: %s. Listed by ECE "
                     "at that level; the flags alone cannot rank them."
                     % (lowest, ", ".join("%s (ECE %.3f)" % (f, Bm.loc["%s@%s" % (f, lowest)].ece) for f in tied)))
        never = [f for f in FACTORS if f not in first]
        if never:
            L.append("Never flagged at the levels tested: %s." % ", ".join(never))
    return "\n".join(L)


# ===========================================================================
# 3. QA: contact sheets and PSNR
# ===========================================================================
def _sheet(panels, row_labels, col_labels, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    nr, nc = len(panels), len(panels[0])
    fig, ax = plt.subplots(nr, nc, figsize=(3 * nc, 3.05 * nr), squeeze=False)
    for i in range(nr):
        for j in range(nc):
            ax[i, j].imshow(panels[i][j])
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
            if i == 0:
                ax[i, j].set_title(col_labels[j], fontsize=12)
        ax[i, 0].set_ylabel(row_labels[i], fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def contact_sheets_and_psnr(src, out_dir, ablation, n_psnr=60):
    out_dir.mkdir(exist_ok=True, parents=True)
    pids = list(src.patients.patient_id)
    pick = [pids[0], pids[len(pids) // 2], pids[-1]]
    base = {pid: src.image(pid, "L") for pid in pick}
    _sheet([[degrade(base[pid], pid, "L", t) for t in TIERS] for pid in pick],
           ["patient %s" % pid for pid in pick], TIERS, out_dir / "tiers_contact_sheet.png")
    # One patient, each factor alone at every level: the reader can see that a
    # row changes one thing only.
    pid = pick[1]
    _sheet([[base[pid]] + [degrade(base[pid], pid, "L", "%s@%s" % (f, lv)) for lv in TIERS[1:]] for f in FACTORS],
           ["%s alone" % f for f in FACTORS], ["clean"] + TIERS[1:], out_dir / "ablation_contact_sheet.png")

    step = max(1, len(pids) // n_psnr)
    sample = pids[::step][:n_psnr]
    rows = []
    for cond in TIERS + ablation:
        v = []
        for p in sample:
            b = src.image(p, "L")
            v.append(psnr(b, degrade(b, p, "L", cond)))
        fin = [x for x in v if np.isfinite(x)]
        rows.append({"condition": cond, "mean_psnr_db": float(np.mean(fin)) if fin else float("inf"),
                     "n_images": len(sample)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "psnr_by_tier.csv", index=False)
    return df


# ===========================================================================
# 4. MAIN
# ===========================================================================
WEIGHT_STEPS = """The RETFound weights could not be loaded from the Hugging Face cache or downloaded.
Steps, in your own terminal (this script never sees your token):
  1. Open https://huggingface.co/YukunZhou/RETFound_mae_natureCFP while signed in and accept the access form.
  2. In this folder:  huggingface-cli login
     and paste a read token at the prompt (create one at https://huggingface.co/settings/tokens).
  3. Rerun:           python audit_retfound_degradation.py
The official file loads with weights_only=True; --trust-checkpoint-pickle should not be needed."""


def bench(src, enc, n, conditions):
    """Time n real images through degrade + encoder (one warm-up batch excluded)
    and project the full run. Writes nothing."""
    items = [(pid, eye) for pid in src.patients.patient_id[: (n + 32) // 2 + 16] for eye in ("L", "R")]
    embed_items(src, enc, "severe", items[:32])                       # warm-up: MPS kernels compile
    t0 = time.time()
    embed_items(src, enc, "severe", items[32:32 + n])
    dt = time.time() - t0
    rate = n / dt
    total = 2 * len(src.patients) * len(conditions)
    say("bench: %d images in %.1fs = %.1f img/s on %s" % (n, dt, rate, enc.info.get("device")))
    say("projected embedding time for %d conditions x %d images: %.1f min"
        % (len(conditions), 2 * len(src.patients), total / rate / 60))
    return rate


def parse_levels(s):
    if s.strip().lower() == "none":
        return []
    lv = [x.strip() for x in s.split(",") if x.strip()]
    bad = [x for x in lv if x not in TIERS[1:]]
    if bad:
        raise SystemExit("unknown ablation level(s): %s (choose from %s)" % (bad, TIERS[1:]))
    return sorted(set(lv), key=TIERS.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--qa-only", action="store_true")
    ap.add_argument("--bench", type=int, default=0, metavar="N", help="time N real images through RETFound and stop")
    ap.add_argument("--ablation-levels", default=",".join(DEFAULT_ABLATION_LEVELS),
                    help="comma list from mild,moderate,severe,extreme, or 'none'")
    ap.add_argument("--n-boot", type=int, default=None, help="default 1000 (200 with --smoke)")
    ap.add_argument("--trust-checkpoint-pickle", action="store_true")
    a = ap.parse_args()
    if a.n_boot is None:
        a.n_boot = 200 if a.smoke else N_BOOT
    levels = parse_levels(a.ablation_levels)
    ablation = ablation_conditions(levels)
    conditions = TIERS + ablation

    root = HERE / ("smoke_out" if a.smoke else ".")
    qa_dir, res_dir, cache_dir = root / "qa", root / "results", root / "cache"
    for d in (qa_dir, res_dir, cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    src = SyntheticSource() if a.smoke else RealSource()
    say("source: %s, %d patients; %d conditions (%d tiers + %d single-factor)"
        % (src.name, len(src.patients), len(conditions), len(TIERS), len(ablation)))
    banner = ("SMOKE RUN: synthetic images and a STUB encoder. Nothing below says anything about RETFound."
              if a.smoke else "Frozen RETFound_mae_natureCFP, China-Fundus-CIMT, trained on clean, tested at every condition.")

    if not a.bench:
        say("\nQA: contact sheets and PSNR")
        ps = contact_sheets_and_psnr(src, qa_dir, ablation)
        say(ps.to_string(index=False))
        tier_psnr = ps.set_index("condition").loc[TIERS, "mean_psnr_db"]
        if not (tier_psnr.diff().dropna() < 0).all():
            say("WARNING: PSNR does not fall monotonically across tiers")
        if a.qa_only:
            return 0

    if a.smoke:
        enc = StubEncoder()
    else:
        try:
            enc = RetFoundEncoder(trust_pickle=a.trust_checkpoint_pickle)
        except Exception as e:
            say("\nREAL RUN DID NOT HAPPEN. Reason: %s: %s" % (type(e).__name__, str(e)[:200]))
            say(WEIGHT_STEPS)
            return 2
    say("\nencoder: %s" % json.dumps(enc.info))
    if a.bench:
        bench(src, enc, a.bench, conditions)
        return 0

    say("\nEmbedding %d conditions" % len(conditions))
    t_start = time.time()
    n = len(src.patients)
    emb = {}
    for c in conditions:
        img_emb = extract_condition(src, enc, c, cache_dir)
        emb[c] = img_emb.reshape(n, 2, -1).mean(axis=1)       # patient = mean of L and R
    t_embed = time.time() - t_start

    say("\nCross-validated fit (train clean, test every condition)")
    res = oof_predictions(src.patients, emb, src.dup_groups, SEED, log=say)
    or_info = image_score_or(res)
    df = metrics_table(res, a.n_boot, conditions)
    df.to_csv(res_dir / "metrics_by_tier.csv", index=False, float_format="%.5f")
    res["folds"].to_csv(res_dir / "fold_log.csv", index=False, float_format="%.5f")
    (res_dir / "image_score_or.json").write_text(json.dumps(or_info, indent=1) + "\n")
    md = collapse_markdown(df, banner, or_info, res["folds"])
    (res_dir / "collapse_table.md").write_text(md + "\n")
    say("\n" + md)
    if ablation:
        amd = ablation_markdown(df, banner, levels)
        (res_dir / "ablation_table.md").write_text(amd + "\n")
        say("\n" + amd)
    (res_dir / "run_manifest.json").write_text(json.dumps({
        "source": src.name, "n_patients": n, "conditions": conditions, "ablation_levels": levels,
        "tier_params": TIER_PARAMS, "camera": CAMERA_VERSION, "seed": SEED, "n_boot": a.n_boot,
        "encoder": enc.info, "embedding_minutes": round(t_embed / 60, 1),
        "total_minutes": round((time.time() - t_start) / 60, 1)}, indent=1) + "\n")
    say("\nModel A AUC %.4f (prior age+sex result on this dataset: 0.8530)" % df[df.model == "A_age_sex"].auc.iloc[0])
    say("embedding %.1f min, total after QA %.1f min" % (t_embed / 60, (time.time() - t_start) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())

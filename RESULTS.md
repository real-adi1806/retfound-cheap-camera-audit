# RETFound cheap-camera audit: results

31 Oct 2026. Every number here was computed from files in `results/`; nothing is from memory.

**Verdict.** On this proxy test, photos that look like they came from a cheap camera barely change how
well frozen RETFound plus age and sex ranks patients (AUC 0.855 on clean photos, 0.851 at the severe
tier), but they make the model over-predict: at the severe tier it gives an average risk of 79% when
71% of patients actually have a thick carotid wall. Refitting only the model's intercept on about 50
local patients photographed with the cheap camera brings the typical simulated clinic back inside every
pre-set calibration limit, but for 86% of clinics to land inside them a clinic needs about 400. On this
proxy test the image adds little to age and sex (AUC 0.853 to 0.855), although its score does carry
independent signal (odds ratio 1.48 per SD, 95% CI 1.19 to 1.83).

What was tested: 2,903 patients from one Chinese hospital (China-Fundus-CIMT), outcome carotid
intima-media thickness of 0.9 mm or more (prevalence 70.8%). Models trained on clean photos in 5
patient-level folds, then every held-out patient scored at five simulated camera tiers. Method details
are in `README.md`.

## Key table

Model B is frozen RETFound image score + age + sex. Model A (age + sex, no image) has AUC 0.853 (0.838
to 0.868) at every tier, because it never sees an image. Flags use limits fixed before the run.

| Tier | AUC (95% CI) | Intercept (95% CI) | Slope | O/E | ECE | Mean predicted risk | Flags |
|---|---|---|---|---|---|---|---|
| clean | 0.855 (0.840 to 0.869) | +0.00 (-0.09 to +0.11) | 1.00 | 1.00 | 0.019 | 70.7% | none |
| mild | 0.854 (0.839 to 0.869) | -0.02 (-0.12 to +0.08) | 1.00 | 1.00 | 0.018 | 71.0% | none |
| moderate | 0.854 (0.839 to 0.868) | -0.27 (-0.36 to -0.17) | 1.06 | 0.95 | 0.038 | 74.4% | intercept |
| severe | 0.851 (0.836 to 0.866) | -0.67 (-0.76 to -0.57) | 1.10 | 0.89 | 0.087 | 79.5% | intercept, ECE, AUC below A |
| extreme | 0.850 (0.835 to 0.864) | -0.84 (-0.93 to -0.74) | 1.12 | 0.87 | 0.108 | 81.6% | intercept, ECE, AUC below A |

Observed prevalence is 70.8% at every tier (same patients). Pre-set limits: |intercept| at most 0.2,
O/E 0.8 to 1.2, slope 0.8 to 1.2, ECE at most 0.05, Model B AUC not below Model A. "AUC below A" at
severe and extreme is a difference of 0.002 to 0.004 on point estimates, well inside the intervals.

How to read it:

- A negative intercept and O/E below 1 both mean the model predicts more risk than there is. The drift
  is close to a constant shift on the logit scale: the slope stays between 1.06 and 1.12, inside its limit.
- No single camera factor trips a flag on its own (`results/ablation_table.md`). Alone, each factor moves
  the intercept by -0.08 to +0.17, with mixed signs; all five together move it by -0.67 at the severe
  level. So the drift comes from the combination. Part of that is likely the README's stated caveat that
  noise and JPEG do more damage on the smaller sensor grid inside a combined tier (a reading, not tested).
- The clean row is near perfect by construction (the second stage is refit on clean images from this
  cohort). It shows the pipeline is sound, not that RETFound is calibrated. The finding is the movement.

Figures:

- `results/fig1_calibration_curves.png`: observed versus predicted in 10 equal-width bins for clean,
  moderate and severe, with patients per bin underneath. The severe curve sits below the diagonal across
  the range.
- `results/fig2_intercept_oe_by_tier.png`: intercept and O/E by tier with 95% bootstrap intervals and the
  pre-set limits shaded.

## Can a clinic fix the drift with its own photos?

The product question: how many local labelled photos does a clinic need to correct a cheap camera?

Simulation (`recalibration.py`): a clinic has N local patients photographed with the cheap camera and
labelled. Using only those N, it refits (i) the intercept alone or (ii) intercept and slope on the
model's degraded-image logit. The corrected model is then scored on every other patient in the cohort.
Local and rest are disjoint at the patient level, and the two duplicate-image pairs are always drawn
together and count as one patient. 1,000 random clinics per N, fixed seed, the same local patients for
both tiers and both methods. Before simulating, the audit's predictions were rebuilt from the cached
embeddings and matched `results/metrics_by_tier.csv` to within 0.000005 on every metric (tested).

Refit the intercept only; median over 1,000 clinics, 90% range in brackets (5th to 95th percentile):

| N | Tier | Intercept | O/E | ECE | Clinics inside all four limits |
|---|---|---|---|---|---|
| none | severe | -0.67 | 0.89 | 0.087 | 0% |
| 25 | severe | -0.03 (-0.92 to +0.80) | 0.99 (0.86 to 1.21) | 0.051 (0.022 to 0.148) | 28% |
| 50 | severe | +0.02 (-0.63 to +0.58) | 1.00 (0.89 to 1.14) | 0.041 (0.022 to 0.104) | 37% |
| 100 | severe | +0.01 (-0.45 to +0.42) | 1.00 (0.92 to 1.10) | 0.036 (0.021 to 0.075) | 55% |
| 200 | severe | -0.01 (-0.33 to +0.31) | 1.00 (0.94 to 1.07) | 0.029 (0.020 to 0.053) | 72% |
| 400 | severe | -0.01 (-0.23 to +0.23) | 1.00 (0.95 to 1.05) | 0.027 (0.019 to 0.044) | 86% |
| none | extreme | -0.84 | 0.87 | 0.108 | 0% |
| 25 | extreme | -0.03 (-0.91 to +0.80) | 0.99 (0.86 to 1.22) | 0.051 (0.023 to 0.147) | 30% |
| 50 | extreme | +0.03 (-0.64 to +0.57) | 1.01 (0.89 to 1.14) | 0.043 (0.023 to 0.106) | 38% |
| 100 | extreme | +0.01 (-0.45 to +0.41) | 1.00 (0.92 to 1.10) | 0.037 (0.023 to 0.074) | 55% |
| 200 | extreme | -0.01 (-0.33 to +0.30) | 1.00 (0.94 to 1.07) | 0.029 (0.022 to 0.053) | 73% |
| 400 | extreme | -0.01 (-0.23 to +0.22) | 1.00 (0.96 to 1.05) | 0.028 (0.022 to 0.045) | 86% |

Answers:

- **Smallest N that brings the median back inside all pre-set limits: 50, at both severe and extreme,
  refitting the intercept only.** At 25 the median misses on ECE alone, by a hair (0.051 against 0.05).
- **Refitting the slope as well never helps here.** Its median needs N = 100, and at every N fewer
  clinics land inside the limits (16% at 50, 32% at 100, 56% at 200, 76% at 400, severe tier). The drift
  is a shift, so estimating a slope only adds noise. At N = 25 the slope refit also failed to converge in
  13 (severe) and 20 (extreme) of 1,000 clinics; those count as outside the limits.
- **The median is not a guarantee for one clinic.** The limit that fails is almost always the intercept:
  ±0.2 on the logit scale needs a lot of events to pin down. With an intercept-only refit, 37% of clinics
  are inside the intercept limit at N = 50, 72% at 200 and 86% at 400 (severe). O/E is inside its limit
  for 99% of clinics from N = 50.
- **Severe and extreme behave almost identically after correction**, because both drifts are mostly a
  shift and the shift is what the refit removes.
- For scale: perfectly calibrated predictions on about 2,900 patients still give ECE around 0.017 from
  sampling alone (README), so the corrected ECE of 0.027 at N = 400 is close to that floor.

Product reading (assumption, not tested): a clinic would need the outcome measured for those N patients
(here, carotid ultrasound), so "about 50 for a typical clinic, a few hundred to be fairly sure" is a cost
in scans, not only in photos. Full table with slopes and both methods: `results/recalibration_table.md`.
Figure: `results/fig3_recalibration.png`.

## Test 1: fine-tuning

**Result (run 31 Oct 2026, 5 folds; `results/finetune/finetune_table.md`).** Fine-tuning the last four blocks adds no ranking on this proxy either: clean AUC 0.852 (0.837 to 0.867), against 0.855 for frozen Model B and 0.853 for age and sex alone. It roughly halves the cheap-camera drift: at the severe tier the intercept is -0.32 against -0.67 frozen and ECE 0.043 against 0.087; at the extreme tier -0.40 against -0.84 and 0.053 against 0.108. The image score's odds ratio is 1.32 per SD (1.06 to 1.64) on clean photos, but its coefficient changes sign in fold 3 (`results/finetune/fold_log_finetune.csv`), so it is not stable.

The design, as prepared before the run:

`finetune_retfound.py` (with `finetune_report.py` for the second stage and tables). Design:

- **Same folds as the audit**, call for call (same seed, duplicate pairs grouped). A test checks fold
  membership against `crossfit.oof_predictions` and, on the real cohort, against the finished
  `results/fold_log.csv` fold sizes and the fold column of `results/oof_predictions_by_tier.csv`.
- **Unfrozen: the last 4 of 24 transformer blocks, fc_norm and a new one-logit head** (50.4M of 303.3M
  parameters, measured). Why: each fold trains on about 1,858 patients (3,716 photos), small for a
  303M-parameter ViT-L; under the official layer-wise learning-rate decay (0.65 per block) the lower blocks
  barely move even in full fine-tuning (block 20 gets 0.65^5 = 0.12 of the head's rate, block 1 gets
  0.65^24, about 0.00003), so freezing them changes little; backward runs through 4 blocks only, which keeps
  the run to a few hours; and the early feature path stays identical to the frozen audit, so a difference
  can be attributed to adapting the top of the network.
- **Official RETFound recipe where it applies** (checked against `main_finetune.py` on GitHub, 31 Oct):
  AdamW, base lr 5e-3 scaled by batch/256, layer decay 0.65, weight decay 0.05 (none on norms and biases),
  drop path 0.2 on its official linear schedule, min lr 1e-6, head initialised with std 2e-5, official
  eval transform (resize 256 bicubic, centre crop 224; tested identical to the audit's). The schedule is
  linear warmup then half-cycle cosine, as in the MAE code RETFound builds on; I did not re-check
  RETFound's current scheduler file.
- **Deliberate departures**: light augmentation only (rotation up to 10 degrees, random 224 crop from 256,
  horizontal flip), no RandAugment or random erasing, because those change colour and contrast and would
  partly train robustness to the camera, while this test is "trained on clean"; no label smoothing,
  because it pulls probabilities toward 0.5 and calibration is the outcome; 1 warmup epoch and at most
  15 epochs with early stopping (patience 3) on patient-level validation log loss, where the official
  script runs 50 epochs and keeps the best.
- **Eyes**: each photo is a training example with its patient's label; at validation and test a patient's
  logit is the mean of the two eyes' logits.
- **Second stage**: unpenalised logistic regression on age + sex + image logit, as in the audit, but
  fitted on each fold's inner validation patients (20%, about 465), whose logits come from a network that
  never trained on them. The audit cross-fits instead; doing that here would mean 5 fine-tunes per fold.
  Those validation patients also chose the stopping epoch, a mild optimism. Model A is fitted on the whole
  training fold, as in the audit.
- **Resume**: after every epoch it saves the trainable weights, AdamW state and history (written to a
  temporary file, then renamed), and saves test logits per condition. Tests show a run killed after
  epoch 1 and resumed ends with bit-identical weights to an unbroken run (CPU, tiny ViT stand-in), that
  a finished fold is never retrained, and that a checkpoint made with a different config is refused. A
  separate check (not in the suite) confirmed the resume test fails if the optimizer state is lost.

Smoke test (tested, 31 Oct, MPS, float32): fold 1, 150 training patients (300 photos), 40 validation,
40 test, 2 epochs, scored at clean and severe. Ran end to end in 59 seconds: training, validation,
checkpointing, scoring, stacking and metrics. Validation log loss fell from 0.645 to 0.587 between the
two epochs; on 40 patients that shows only that it learns. Measured throughput: training 17.5 photos per
second, validation 24.7, scoring with degradation 22.8.

Projection (from that 300-photo burst; a multi-hour run could be slower if the laptop throttles, not
tested): one full-size epoch is about 250 seconds (4.2 minutes) including validation; scoring all five
tiers for all folds is about 24 minutes. Total: about 1.8 hours if every fold stops at the earliest
possible epoch (4), 3.2 hours at 8 epochs per fold, 5.6 hours if every fold runs all 15.

Launch command (resumable: after a kill, run the same line again):

```
nohup python finetune_retfound.py > finetune-run.log 2>&1 &
```

Checkpoints go to `finetune_out/` (about 0.8 GB while a fold trains, 0.2 GB per finished fold); results to
`results/finetune/` (`finetune_table.md` sets the fine-tuned model beside frozen Model B and Model A).

## Limits

- **The camera is simulated.** The degradation is a model of a cheap camera, with tier magnitudes set by
  judgement on real photos, not measured from any device. Motion blur, focus hunting, eyelash shadows and
  a smaller field of view are not modelled.
- **CIMT is a proxy.** A wall thickness measured by ultrasound, with no follow-up. Nothing here predicts a
  heart attack or a stroke.
- **Frozen features.** The key table uses the frozen encoder and a linear head. Fine-tuning (test 1) halves
  the drift but does not remove it.
- **One Chinese hospital**, and the 0.9 mm cut is the dataset authors' choice.
- **Clean-row calibration is good by construction**; only the movement under degradation is a finding.
- **The recalibration simulation changes only the camera.** The local clinic's patients come from the same
  hospital as the training data, so a real clinic with a different case mix would face a second shift on
  top. The pooled predictions come from five fold models rather than one deployed model.
- **The flags are this audit's own limits**, chosen in advance, not universal standards.
- **Licence**: RETFound weights are CC BY-NC 4.0, non-commercial; they cannot ship in a paid product.

## Reproduce

```
python recalibration.py      # rebuilds predictions from the cache, simulation, fig 3 (about 30 s, CPU)
python report_figures.py     # figs 1 and 2
python -m pytest tests -q
```

New files from this step: `RESULTS.md`, `recalibration.py`, `report_figures.py`, `finetune_retfound.py`,
`finetune_report.py`, `tests/test_recalibration.py`, `tests/test_finetune.py`, and in `results/`:
`oof_predictions_by_tier.csv`, `recalibration_draws.csv`, `recalibration_summary.csv`,
`recalibration_table.md`, `fig1_calibration_curves.png`, `fig2_intercept_oe_by_tier.png`,
`fig3_recalibration.png`. The finished audit files were not changed.

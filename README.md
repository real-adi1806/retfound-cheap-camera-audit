# retfound-cheap-camera-audit

[![tests](https://github.com/real-adi1806/retfound-cheap-camera-audit/actions/workflows/tests.yml/badge.svg)](https://github.com/real-adi1806/retfound-cheap-camera-audit/actions/workflows/tests.yml) ![licence CC BY-NC 4.0](https://img.shields.io/badge/licence-CC%20BY--NC%204.0-lightgrey)

**Does a retinal foundation model keep its calibration on simulated cheap-camera photos?** This audit trains on clean fundus photos only, then scores every held-out patient at five simulated camera quality tiers and at each camera artefact on its own. The model is frozen RETFound plus age and sex, predicting a thick carotid wall (CIMT 0.9 mm or more) in 2,903 patients from the public China-Fundus-CIMT dataset.

![The same eye at the five simulated camera tiers, from clean to extreme](results/fig0_camera_tiers.png)

*One patient's photo at each simulated camera tier (cropped from `qa/tiers_contact_sheet.png`). Every held-out patient was scored at every tier.*

![Calibration curves for frozen RETFound plus age and sex at each simulated camera tier](results/fig1_calibration_curves.png)

**Not a medical device. Not for clinical use.**

## Results

Cheap-camera photos barely change how well the model ranks patients (AUC 0.855 on clean photos, 0.851 at the severe tier), but they make it over-predict: at the severe tier it gives an average risk of 79.5% when 70.8% of patients have a thick carotid wall. AUC cannot see that drift. Refitting only the intercept on about 50 local patients photographed with the cheap camera brings the typical simulated clinic back inside every pre-set calibration limit; for 86% of clinics to land inside them, a clinic needs about 400. Fine-tuning the last four RETFound blocks roughly halves the drift but does not remove it. On this proxy the image adds little to age and sex (AUC 0.853 for age and sex alone).

| Tier | AUC (95% CI) | Intercept (95% CI) | Slope | O/E | ECE | Mean predicted risk | Flags |
|---|---|---|---|---|---|---|---|
| clean | 0.855 (0.840 to 0.869) | +0.00 (-0.09 to +0.11) | 1.00 | 1.00 | 0.019 | 70.7% | none |
| mild | 0.854 (0.839 to 0.869) | -0.02 (-0.12 to +0.08) | 1.00 | 1.00 | 0.018 | 71.0% | none |
| moderate | 0.854 (0.839 to 0.868) | -0.27 (-0.36 to -0.17) | 1.06 | 0.95 | 0.038 | 74.4% | intercept |
| severe | 0.851 (0.836 to 0.866) | -0.67 (-0.76 to -0.57) | 1.10 | 0.89 | 0.087 | 79.5% | intercept, ECE, AUC below A |
| extreme | 0.850 (0.835 to 0.864) | -0.84 (-0.93 to -0.74) | 1.12 | 0.87 | 0.108 | 81.6% | intercept, ECE, AUC below A |

Observed prevalence is 70.8% at every tier (same patients). The flags use limits fixed before the run: |intercept| at most 0.2, O/E and slope 0.8 to 1.2, ECE at most 0.05, AUC not below the age-and-sex model (A). The full results, the recalibration simulation and the fine-tuning test are in [`RESULTS.md`](RESULTS.md); the method, camera model and limits follow below.

## Run

```
pip install -r requirements.txt                 # Python 3.12
python -m pytest tests -q                        # known-answer and property tests
python audit_retfound_degradation.py --smoke     # synthetic images, STUB encoder, no downloads
python audit_retfound_degradation.py --qa-only   # contact sheets + PSNR on the real photos, no weights
python audit_retfound_degradation.py --bench 256 # time real images through RETFound, writes nothing
python audit_retfound_degradation.py             # the real run
```

The real photos: download China-Fundus-CIMT (CC0, [doi 10.6084/m9.figshare.27907056](https://doi.org/10.6084/m9.figshare.27907056)) into `data/`, so that `data/data_info.json` and `data/Fundus_CIMT_2903 Dataset/` exist, or set `CIMT_DATA_DIR` to that folder. The same layout as [fundus-cimt-calibration-audit](https://github.com/real-adi1806/fundus-cimt-calibration-audit).

The real run needs `YukunZhou/RETFound_mae_natureCFP` in the Hugging Face cache (it is gated; accept
the terms while signed in and run `huggingface-cli login` in your own terminal). The script
looks in the cache first and only downloads if the file is missing. The checkpoint loads with
`weights_only=True`; the only non-tensor object in it is the training `argparse.Namespace`, which is
allowlisted, so `--trust-checkpoint-pickle` is not needed for the official file.

Runtime, measured 31 Oct on the M5 (MPS, float32): 23.8 images per second end to end, and the model
alone runs at 25 to 26 per second, so the GPU is the limit. The default run is 5 tiers plus 5 factors
at 2 levels (moderate, severe) = 15 conditions x 5,806 images, about 61 minutes of embedding plus about
2 minutes for QA, fitting and the bootstrap. `--ablation-levels severe` cuts it to 10 conditions, about
42 minutes. All four levels (25 conditions) would take about 100 minutes. These come from a short
burst; a long run could be slower if the laptop throttles (not tested). Embeddings are cached per
condition, so an interrupted run resumes where it stopped.

Outputs: `results/metrics_by_tier.csv` (one row per model and condition, with `condition`, `factor`
and `level` columns), `results/collapse_table.md` (tiers), `results/ablation_table.md` (one factor at
a time), `results/fold_log.csv`, `results/image_score_or.json`, `results/run_manifest.json`, and
`qa/` (contact sheets, PSNR). Smoke outputs go to `smoke_out/`.

## The camera model (camera.py)

Five factors, applied in the order light meets them, then the image goes back to its native 512 px grid:

1. **Optics**, four artefacts together: vignetting (a small or decentred pupil starves the edge of the
   field of light), a colour cast (flash spectrum or white balance; clipped highlights are spared, as a
   camera's own processing would), veiling haze from scattered flash light (contrast falls, dark vessels
   lift toward the veil), and a soft, partly transparent reflex arc near the field edge (cornea or
   condensing lens).
2. **Blur**: defocus, as a Gaussian point spread function.
3. **Resolution**: fewer sensor pixels (box downsample).
4. **Noise**: Poisson shot noise plus Gaussian read noise, on the sensor grid.
5. **JPEG**, on the sensor grid.

| Tier | Haze | Vignette | Reflex | Cast | Blur sigma (px) | Resolution divisor | Photons at full white | Read noise | JPEG quality |
|---|---|---|---|---|---|---|---|---|---|
| clean | none, exact identity | | | | | | | | |
| mild | 0.08 | 0.15 | 0.18 | 0.03 | 1.0 | 1.5 | 4000 | 0.003 | 88 |
| moderate | 0.15 | 0.28 | 0.30 | 0.05 | 1.5 | 2.0 | 1500 | 0.005 | 75 |
| severe | 0.22 | 0.40 | 0.42 | 0.08 | 2.0 | 2.5 | 600 | 0.007 | 60 |
| extreme | 0.28 | 0.52 | 0.55 | 0.11 | 2.6 | 3.0 | 300 | 0.010 | 45 |

The values are judgement, tuned by eye on real photos, not measured from any device. Extreme was tuned
so the disc and the main arcades survive: harsh enough that a quality check would plausibly reject it,
not destroyed. A first pass (photons 40, JPEG 25) left no vessels at all and was discarded.

Why these artefacts, and where they come from:

- Shen Z, Fu H, Shen J, Shao L. Modeling and enhancing low-quality retinal fundus images.
  arXiv:2005.05594 (2020). A clinically motivated degradation model with three parts: light
  transmission disturbance (contrast and brightness change, local over- and under-exposure), image
  blurring (Gaussian, plus noise), and retinal artefacts. The haze, uneven exposure and Gaussian
  defocus here follow that structure.
- Iqbal U. Smartphone fundus photography: a narrative review. Int J Retina Vitreous 2021;7:44,
  doi:10.1186/s40942-021-00313-9. Glare from the phone's flash reflecting off the condensing lens,
  room-light reflections, and difficulty holding focus.
- Wintergerst MWM et al. A novel device for smartphone-based fundus imaging and documentation in
  clinical practice: comparative image analysis study. JMIR mHealth uHealth 2020;8(7):e17480,
  doi:10.2196/17480. Against a desktop camera, smartphone images had more reflex artefacts and were less
  sharp; glare rose toward the periphery. Contrast and illumination did not differ significantly in that
  study, but its eyes were dilated. Read from the abstract; the full text did not load.
- Vignetting from a small pupil is physical reasoning for non-mydriatic capture, not a number from
  these papers.

The encoder resizes 512 px to 256 px before it sees anything, so blur below about 1 px and a resolution
divisor below 2 are largely absorbed by that resize. The model's centre crop (224 of 256) also drops the
outer 6% per side; the reflex arc peaks at 0.80 to 0.90 of the field radius so it stays inside the crop.

Every random draw is seeded from (patient, eye, factor, level), so reruns are byte-identical and
`optics@severe` draws the same reflex, cast and vignette as the severe tier.

## One problem at a time (ablation)

`blur@severe` means blur alone at the value the severe tier uses, everything else clean; the same for
optics, resolution, noise and JPEG. A test confirms each single-factor condition runs only its own step
with exactly the tier's values. `results/ablation_table.md` names the factor that trips a calibration flag
at the lowest level; if several tie it lists them by ECE rather than picking one, and if clean is already
flagged it declines to name any. Caution: alone, noise and JPEG act on the full 512 px grid; inside a
combined tier they act on the smaller sensor grid and are then enlarged, so the same setting does more
damage there. PSNR (`qa/psnr_by_tier.csv`) ranks optics as by far the largest pixel change because haze
and vignetting touch every pixel; that says nothing about what the model is sensitive to.

## Method in brief

- Encoder: frozen RETFound ViT-L/16 at 224 px on the official fine-tuning feature path
  (`models_vit.py`, `global_pool=True`, the `main_finetune.py` default): mean of the 196 patch tokens
  (CLS excluded) after block 24, then `fc_norm`. The checkpoint is an MAE pretraining file (encoder,
  decoder, optimizer state, epoch 800) with `norm.*` but no `fc_norm.*`, so, exactly as in the official
  code, `norm` is dropped and `fc_norm` keeps its fresh LayerNorm init (weight 1, bias 0). Checked: our
  embeddings are identical (max difference 0.0) to stock timm's own average-pool path loaded with the same
  weights, and every embedding has mean 0 and SD 1. Preprocessing is the official eval transform (bicubic
  resize to 256, centre crop 224, ImageNet mean and std). A patient embedding is the mean of both eyes.
  The cache manifest records all of this, plus the checkpoint SHA-256 and the Hugging Face commit.
- Folds: 5-fold `StratifiedGroupKFold`, fixed seed. The two duplicate-image id pairs (re-hashed: exactly
  4 shared files) share a group, in the folds and in the bootstrap. All 2,903 patients are kept.
- Model A: age + sex, unpenalised logistic regression.
- Model B, two stages, all inside each outer training fold, all on clean images:
  1. An image score: L2 logistic regression on the embedding ALONE (standardised inside each inner
     fold), C chosen from 1e-5 to 1 by 5-fold inner CV on log loss. Training rows get out-of-fold scores
     from that inner split; test rows, at every condition, get scores from the model refit on the whole
     outer training fold.
  2. An UNPENALISED logistic regression on age + sex + image score. Age and sex are never shrunk, so B
     cannot lose to A just because of the penalty. A test checks the age and sex score equations are zero.
  Secondary output: the image score's odds ratio per SD, adjusted for age and sex, on clean images
  (`results/image_score_or.json`), from the out-of-fold scores z-scored within each test fold.
- Metrics on pooled out-of-fold predictions: AUC, Brier, ECE (10 equal-width bins), O/E, calibration
  intercept (logit(p) as offset) and slope (coefficient on logit(p)), as in Van Calster et al. Bootstrap
  CIs: 1,000 resamples of patients (duplicate pairs counted once). They cover evaluation uncertainty only,
  not refitting. The ECE interval is not centred on its estimate: resampling adds noise and noise
  inflates ECE, so the percentile interval sits mostly above the point value (in the smoke run, 0.053 with
  an interval of 0.053 to 0.135). Read the ECE interval as an upper range.
- Collapse flags (slope outside 0.8 to 1.2, absolute intercept above 0.2, O/E outside 0.8 to 1.2,
  ECE above 0.05, B AUC below A AUC) were chosen in advance for this audit. They are not universal standards.
- Reading the clean row: the second stage is refit on clean images from the same cohort, so slope near 1,
  intercept near 0 and O/E near 1 on clean images are expected by construction (a simulation at this size
  gave slope 0.99, intercept within 0.005, O/E 1.00). They show the pipeline is sound, not that RETFound is
  calibrated. The finding is how the degraded rows move. For scale, perfectly calibrated predictions at
  n = 2,903 still give ECE around 0.017 (95th percentile 0.025) from sampling alone.

## Licences

- This repository: CC BY-NC 4.0 (`LICENSE`), the same licence as RETFound, because `encoders.py` builds
  the model the way RETFound's own `models_vit.py` does. Copyright 2026 Adithya Krishnan. Research use, non-commercial.
- RETFound weights: CC BY-NC 4.0 (Hugging Face model card; the code repository LICENSE is the CC BY-NC 4.0
  text too). **Non-commercial. The weights cannot ship in a paid product.** This audit is research use.
- China-Fundus-CIMT: the Figshare deposit is CC0 1.0; the Scientific Data paper is CC BY-NC-ND 4.0.
  They govern different works (the data versus the article text). Not legal advice.

## Limits

- CIMT is a wall thickness measured by ultrasound. No one was followed up. Nothing here predicts a heart attack or stroke.
- One Chinese hospital cohort. The 0.9 mm cut is the dataset authors' choice.
- The degradation is a model of a cheap camera, not a measurement of one. Its magnitudes are judgement.
  Real devices also show motion blur, focus hunting, eyelash shadows and a smaller field of view, none of
  which is modelled here. Defocus is Gaussian; a real defocus blur is closer to a disc.
- The key table is the frozen encoder plus a linear head. Fine-tuning halves the drift (RESULTS.md, test 1); training on degraded images is untested.
- The smoke run uses a stub encoder. Its numbers say nothing about RETFound.

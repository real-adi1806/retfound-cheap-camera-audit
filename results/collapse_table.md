Frozen RETFound_mae_natureCFP, China-Fundus-CIMT, trained on clean, tested at every condition.

Model A (age + sex) AUC 0.8534, Brier 0.1353; it uses no image, so it is one reference line for all tiers.

Collapse flags, fixed in advance for this audit (NOT universal standards): slope outside 0.8 to 1.2; absolute intercept above 0.2; O/E outside 0.8 to 1.2; ECE (10 equal-width bins) above 0.05; Model B AUC below Model A AUC (point estimates). A flagged cell is marked with an asterisk.

| Tier | AUC (95% CI) | AUC vs clean | AUC vs A | Slope | Intercept | O/E | ECE | Brier | Flags |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.855 (0.840 to 0.869) | +0.000 | +0.002 | 1.00 | +0.00 | 1.00 | 0.019 | 0.1349 | none |
| mild | 0.854 (0.839 to 0.869) | -0.001 | +0.001 | 1.00 | -0.02 | 1.00 | 0.018 | 0.1350 | none |
| moderate | 0.854 (0.839 to 0.868) | -0.001 | +0.000 | 1.06 | -0.27* | 0.95 | 0.038 | 0.1377 | intercept |
| severe | 0.851 (0.836 to 0.866)* | -0.004 | -0.002 | 1.10 | -0.67* | 0.89 | 0.087* | 0.1487 | intercept, ECE, AUC<A |
| extreme | 0.850 (0.835 to 0.864)* | -0.005 | -0.004 | 1.12 | -0.84* | 0.87 | 0.108* | 0.1561 | intercept, ECE, AUC<A |

The first tier where calibration trips a pre-set flag is moderate (clean was within all four calibration limits).

Reading the clean row: the second stage is refit on clean images from the same cohort, so an intercept near 0 and O/E near 1 on clean images are expected by construction. They show the pipeline is sound; they are not evidence that RETFound is well calibrated. The finding is how the rows below clean move.

Secondary output, clean images: the cross-fitted image score's odds ratio per SD, adjusted for age and sex, is 1.48 (95% CI 1.19 to 1.83, p = 0.00041, n = 2903; out-of-fold clean image score, z-scored within each test fold; Wald 95% CI; adjusted for age and sex).

Embedding model L2 strength C chosen per outer fold: 0.001, 0.001, 0.001, 0.001, 0.001.
Bootstrap intervals are over patients (duplicate-image pairs counted once) on pooled out-of-fold predictions; they do not include model refitting variability.

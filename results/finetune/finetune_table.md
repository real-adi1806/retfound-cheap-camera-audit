Fine-tuned RETFound (last blocks + head, clean photos only) + age + sex, China-Fundus-CIMT.

Model A (age + sex) AUC 0.8534.

Collapse flags, fixed in advance for this audit (NOT universal standards): slope outside 0.8 to 1.2; absolute intercept above 0.2; O/E outside 0.8 to 1.2; ECE (10 equal-width bins) above 0.05; Model B AUC below Model A AUC (point estimates). A flagged cell is marked with an asterisk.

| Tier | FT AUC (95% CI) | Frozen B AUC | FT slope | FT intercept | FT O/E | FT ECE | Frozen B intercept | Frozen B ECE | FT flags |
|---|---|---|---|---|---|---|---|---|---|
| clean | 0.852 (0.837 to 0.867) | 0.855 | 0.94 | -0.01 | 1.00 | 0.018 | +0.00 | 0.019 | AUC<A |
| mild | 0.851 (0.836 to 0.866) | 0.854 | 0.93 | -0.01 | 1.00 | 0.020 | -0.02 | 0.018 | AUC<A |
| moderate | 0.851 (0.835 to 0.865) | 0.854 | 0.98 | -0.18 | 0.97 | 0.026 | -0.27 | 0.038 | AUC<A |
| severe | 0.847 (0.831 to 0.861) | 0.851 | 1.01 | -0.32 | 0.94 | 0.043 | -0.67 | 0.087 | intercept, AUC<A |
| extreme | 0.843 (0.827 to 0.857) | 0.850 | 0.99 | -0.40 | 0.93 | 0.053 | -0.84 | 0.108 | intercept, ECE, AUC<A |

Image logit odds ratio per SD, adjusted for age and sex, clean: 1.32 (95% CI 1.06 to 1.64).
Second stage fitted on each fold's inner validation patients; Model A on the whole training fold.

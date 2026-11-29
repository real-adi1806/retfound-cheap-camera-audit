Frozen RETFound_mae_natureCFP, China-Fundus-CIMT, trained on clean, tested at every condition.

ONE PROBLEM AT A TIME. Each factor is applied ALONE at the parameter value the combined tier of the same name uses; everything else stays clean. Trained on clean images, as in the main table. The combined rows are repeated for comparison.

Caution: alone, every factor acts on the native 512 px grid. Inside a combined tier, noise and JPEG act on the smaller sensor grid and are then enlarged, so the same photon count or JPEG quality does more damage there than it does alone.

Collapse flags, fixed in advance for this audit (NOT universal standards): slope outside 0.8 to 1.2; absolute intercept above 0.2; O/E outside 0.8 to 1.2; ECE (10 equal-width bins) above 0.05; Model B AUC below Model A AUC (point estimates). A flagged cell is marked with an asterisk.

| Factor | Level | AUC (95% CI) | AUC vs clean | Slope | Intercept | O/E | ECE | Brier | Flags |
|---|---|---|---|---|---|---|---|---|---|
| optics | moderate | 0.855 (0.840 to 0.869) | -0.000 | 1.00 | -0.05 | 0.99 | 0.020 | 0.1351 | none |
| optics | severe | 0.854 (0.839 to 0.869) | -0.001 | 1.01 | -0.06 | 0.99 | 0.020 | 0.1352 | none |
| blur | moderate | 0.854 (0.839 to 0.868) | -0.001 | 0.99 | +0.13 | 1.03 | 0.020 | 0.1354 | none |
| blur | severe | 0.854 (0.839 to 0.868) | -0.001 | 1.00 | +0.08 | 1.02 | 0.018 | 0.1352 | none |
| resolution | moderate | 0.855 (0.840 to 0.869) | +0.000 | 0.99 | +0.07 | 1.01 | 0.020 | 0.1349 | none |
| resolution | severe | 0.855 (0.840 to 0.869) | -0.000 | 0.98 | +0.16 | 1.03 | 0.022 | 0.1355 | none |
| noise | moderate | 0.855 (0.840 to 0.869) | -0.000 | 1.00 | -0.08 | 0.99 | 0.021 | 0.1353 | none |
| noise | severe | 0.855 (0.840 to 0.869) | -0.000 | 1.01 | -0.07 | 0.99 | 0.021 | 0.1352 | none |
| jpeg | moderate | 0.855 (0.840 to 0.869) | -0.000 | 1.01 | +0.11 | 1.02 | 0.022 | 0.1351 | none |
| jpeg | severe | 0.854 (0.839 to 0.869) | -0.001 | 1.02 | +0.17 | 1.03 | 0.026 | 0.1355 | none |
| all five (combined tier) | moderate | 0.854 (0.839 to 0.868) | -0.001 | 1.06 | -0.27* | 0.95 | 0.038 | 0.1377 | intercept |
| all five (combined tier) | severe | 0.851 (0.836 to 0.866)* | -0.004 | 1.10 | -0.67* | 0.89 | 0.087* | 0.1487 | intercept, ECE, AUC<A |

No single factor trips a calibration flag at the levels tested (moderate, severe).

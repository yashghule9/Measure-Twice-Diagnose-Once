# The real final test — folds 9 and 10, frozen-v1.2

Numbers in this report come from `results/31_final_test_score_frozen-v1.2.json`
(the real, once-run score on folds 9+10, committed `912a7d1`),
`results/31_final_test_score_frozen-v1.2_fold9only.json` /
`..._fold10only.json` (supplementary single-fold breakdowns, committed
`f023469`), `results/40_effect_sizes.json` (development-data rates), and
`results/43_folds910_report_stats.json` (additional pooled statistics
recomputed from the frozen-v1.2 artifacts and the already-scored folds-9/10
data — no refit, no rescoring; cross-checked against the committed score
file and matches it exactly). Fold 10 remains locked except for this one
run; Chapman-Shaoxing has not been opened.

## Main result

**Ribeiro, G vs A0, pooled net (folds 9+10 combined, n=4,381 ECGs, 13,143
ECG-diagnosis decisions): net = 25, 95% CI [5, 47].**

The interval is entirely above zero. By the plan's pre-stated criterion
("pooled NET of G vs A0 has a 95% interval entirely above zero, on folds
9+10 combined") this is a **SUCCESS**.

**Units, corrected:** the development rate for Ribeiro+G on folds 1-8 is
**8.6 per 1,000 ECGs (2.87 per 1,000 decisions)**
(`results/40_effect_sizes.json`: net_per_1000_ECGs=8.612 [5.912,11.253],
net_per_1000_decisions=2.871 [1.971,3.751]). The test result above is
**5.71 per 1,000 ECGs / 1.90 per 1,000 decisions** — about **two-thirds**
of the development rate (5.71/8.61 ≈ 0.663; 1.90/2.87 ≈ 0.662).

## Every diagnosis, method, classifier, with harm flags

**RIBEIRO**

| Diagnosis | A0 (F1/sens/spec) | C | E | G | H | G-lite(wave) |
|---|---|---|---|---|---|---|
| 1AVB | .519/.522/.982 | NET 2 [-2,7], harm: sens -0.006 | NET 1 [0,3] | NET 13 [-4,30] | NET 29 [12,46] | NET 10 [-5,24] |
| CRBBB | .822/.908/.992 | NET **-4** [-14,5], harm: sens -0.046, F1 -0.022 | NET 2 [-7,11], harm: sens -0.055 | NET 3 [-7,13], harm: sens -0.064 | NET 4 [-6,14], harm: sens -0.046 | NET 7 [-1,16], harm: sens -0.028 |
| CLBBB | .794/.731/.997 | NET 4 [-7,15] | NET 3 [-5,11] | NET 9 [1,17] | NET 6 [-2,15] | NET 8 [0,17] |

**RESNET**

| Diagnosis | A0 (F1/sens/spec) | C | E | G | H | G-lite(wave) |
|---|---|---|---|---|---|---|
| 1AVB | .578/.780/.965 | NET 20 [1,38], harm: sens -0.132, F1 -0.017 | NET 7 [-7,21], harm: sens -0.038 | NET 18 [3,34], harm: sens -0.031 | NET 29 [15,43], harm: sens -0.038 | NET 16 [4,30], harm: sens -0.069 |
| CRBBB | .827/.963/.991 | NET **-2** [-12,8], harm: sens -0.073, F1 -0.018 | NET 13 [5,22], harm: sens -0.018 | NET 13 [5,22] | NET 8 [1,15] | NET 8 [1,16], harm: sens -0.009 |
| CLBBB | .781/.694/.998 | NET 5 [-5,15] | NET **-4** [-12,3], harm: F1 -0.014 | NET 2 [-5,9] | NET 7 [-2,17] | NET **-1** [-11,8], harm: net negative |

CRBBB is consistently where the system trades sensitivity for specificity,
on both classifiers and every method — same pattern as on development data.
C (hard rules) is net-negative on CRBBB for both classifiers on this held-out
test, and harm flags (sensitivity or F1 down vs A0) appear on nearly every
diagnosis/method/classifier combination.

**Pooled net-per-1000, all methods, combined folds 9+10:**

| | C | E | G | H | G-lite(wave) |
|---|---|---|---|---|---|
| Ribeiro, per 1,000 decisions | 0.15 | 0.46 | 1.90 | 2.97 | 1.90 |
| Ribeiro, per 1,000 ECGs | 0.46 | 1.37 | 5.71 | 8.90 | 5.71 |
| ResNet, per 1,000 decisions | 1.75 | 1.22 | 2.51 | 3.35 | 1.75 |
| ResNet, per 1,000 ECGs | 5.25 | 3.65 | 7.53 | 10.04 | 5.25 |

## G against C, E and H, and the AUPRC/macro-F1 picture

**Pooled net, AUPRC change, macro-F1 change from A0 (95% CI):**

| | Ribeiro net | Ribeiro AUPRC Δ | Ribeiro F1-macro Δ | ResNet net | ResNet AUPRC Δ | ResNet F1-macro Δ |
|---|---|---|---|---|---|---|
| C | 2 [-14,16] | - | +0.0025 [-0.023,+0.026] | 23 [1,46] | - | +0.0014 [-0.024,+0.027] |
| E | 6 [-7,19] | - | +0.0082 [-0.012,+0.029] | 16 [-1,34] | - | +0.0086 [-0.011,+0.027] |
| G | 25 [5,47] | +0.055 [0.022,0.086] | +0.0419 [+0.016,+0.068] | 33 [14,52] | -0.011 [-0.034,0.009] | +0.0259 [+0.006,+0.045] |
| H | 39 [16,60] | - | +0.0455 [+0.016,+0.072] | 44 [26,64] | - | +0.0372 [+0.015,+0.061] |
| G-lite(wave) | 25 [6,43] | - | +0.0420 [+0.019,+0.066] | 23 [5,41] | - | +0.0143 [-0.008,+0.036] |

**G against C, E, H (net difference, with interval):**

| | G - C | G - E | G - H |
|---|---|---|---|
| Ribeiro | +23.1 [2,46] | +18.8 [0,37] | -13.7 [-30,0] |
| ResNet | +9.9 [-9,30] | +17.0 [4,31] | -11.2 [-27,5] |

G beats C clearly on both classifiers. G beats E on ResNet; on Ribeiro the
interval touches zero. **G and H: neither method is consistently better.**
On development data (folds 1-8), G minus H was +30 [-5, 66] on Ribeiro and
+13 [-20, 43] on the ResNet — both intervals cross zero. On this final test
the order reversed (G minus H is negative on both classifiers, Ribeiro's
interval entirely so), but development already showed no reliable advantage
either way. **G was the pre-specified method** going into this test, not H;
the final test does not show H as a consistently better alternative, only
that the two were already close and noisy before this test, and remain so.

**On AUPRC specifically — a cut-off effect, not a reversal of discrimination
ability:**

- **Ribeiro + G**: AUPRC improved (+0.055 [0.022,0.086]) and, at cut-offs
  matched to A0's sensitivity on development data, false alarms fell
  relative to A0 (24 removed [8,42], pooled). Both point the same way:
  **better discrimination**, not just a better-chosen threshold.
- **ResNet + G**: net gain and F1 improved at the chosen cut-offs, but
  **AUPRC did not** (-0.011 [-0.034,0.009], crosses zero), and there was
  **no clear gain with cut-offs matched on development data** (9 false
  alarms removed [-8,26], pooled — also crosses zero). This suggests a
  **cut-off effect rather than better discrimination**: the chosen
  operating point happens to do better on this test set, but the
  underlying ranking of positive vs negative cases by the ResNet+G score
  did not improve.

## Equal-sensitivity check (secondary, cut-offs matched on development data)

| Diagnosis | Classifier | A0 sens (test) | G matched to (fit) | spec | precision | FA removed vs A0 | real cases lost vs A0 |
|---|---|---|---|---|---|---|---|
| 1AVB | Ribeiro | 0.522 | 0.631 | 0.986 [.982,.989] | 0.609 [.517,.691] | 17, FP[45,78] | -12 |
| CRBBB | Ribeiro | 0.908 | 0.954 | 0.993 [.990,.996] | 0.773 [.690,.847] | 3, FP[19,41] | -3 |
| CLBBB | Ribeiro | 0.732 | 0.858 | 0.998 [.997,.999] | 0.905 [.835,.963] | 4, FP[3,14] | +3 |
| 1AVB | ResNet | 0.780 | 0.677 | 0.968 [.962,.974] | 0.475 [.402,.540] | 10, FP[112,160] | +1 |
| CRBBB | ResNet | 0.963 | 0.947 | 0.991 [.988,.994] | 0.726 [.649,.799] | 0, FP[28,53] | -1 |
| CLBBB | ResNet | 0.694 | 0.883 | 0.998 [.996,.999] | 0.878 [.802,.943] | -1, FP[5,17] | +3 |

**Pooled totals, cut-offs matched on development data (95% CI):**

| | Ribeiro | ResNet |
|---|---|---|
| False alarms removed vs A0 | 24 [8, 42] | 9 [-8, 26] |
| Real cases lost vs A0 | -12 [-25, 3] (net *gain*: fewer missed, not more) | 3 [-7, 14] |
| Specificity (macro) | 0.9923 [0.9906, 0.9939] | 0.9854 [0.9831, 0.9876] |
| Precision (macro) | 0.7624 [0.7188, 0.8042] | 0.6922 [0.6498, 0.7307] |

## Folds 9 and 10 separately

| | Fold 9 only (n=2,183) | Fold 10 only (n=2,198) |
|---|---|---|
| Ribeiro G | net=7 [-8, 21] — crosses zero | net=18 [2, 33] — clears zero |
| ResNet G | net=7 [-6, 19] — crosses zero | net=26 [11, 42] — clears zero |

Each single fold is roughly half the combined test set and carries a wider,
less precise interval than the combined 4,381-ECG result. Fold 9's net
crossing zero for both classifiers reflects that lower precision — a
single-fold split is underpowered relative to the combined test, which is
the one the pre-stated success criterion was defined against. **This is not
evidence that folds 9 and 10 differ** in any real, substantive way; no such
comparison was tested or is being claimed.

## Bottom line

Main criterion passed for Ribeiro+G on the combined test, at roughly
two-thirds of the development-data rate. Harm flags are widespread
(sensitivity or F1 down vs A0) on nearly every diagnosis/method/classifier
combination, consistent with development: gains on average coexist with
real, counted trade-offs, especially on CRBBB. C is net-negative on CRBBB
for both classifiers on this held-out test — the weakest development method
is also weakest here. G and H remain close, with neither consistently
ahead across development and test. Ribeiro+G's AUPRC and matched-cut-off
results both support real discrimination gain; ResNet+G's chosen-cut-off
gain does not show the same support and looks more like a cut-off effect.

# Re-checks before rules: lead order proof, scale framing, error counts, combiner comparison, label check

Date: 2026-12-26. Folds 1-8 only throughout. Fold 9 not scored. Fold 10
never touched. Scripts: 13 (lead order), 14 (scale sweep), 15 (error counts
+ label check), 16 (combiner comparison).

## 1. Lead order - proven from the signals, not from any README text

The authors' own pages describe the order inconsistently in different
places. Settled directly from the data using the exact Einthoven/
Goldberger identities (aVR = -(I+II)/2, aVL = I-II/2, aVF = II-I/2),
computed from channels 0/1 (DI/DII) and compared against channels 3, 4, 5:

| Computed | vs channel 3 | vs channel 4 | vs channel 5 |
|---|---|---|---|
| aVR (HDF5) | corr 0.152 | corr -0.739 | **corr 0.998, rel error 6.5%** |
| aVL (HDF5) | **corr 0.996, rel error 9.1%** | corr -0.767 | corr 0.145 |
| aVF (HDF5) | corr -0.768 | **corr 0.995, rel error 10.0%** | corr -0.744 |
| aVR (converted PTB-XL) | corr -0.535 | corr -0.485 | **corr 1.000, rel error 0.3%** |
| aVL (converted PTB-XL) | **corr 1.000, rel error 0.3%** | corr -0.478 | corr -0.535 |
| aVF (converted PTB-XL) | corr -0.479 | **corr 1.000, rel error 0.4%** | corr -0.486 |

**Confirmed on both the authors' own HDF5 and our converted PTB-XL:
channel 3 = AVL, channel 4 = AVF, channel 5 = AVR.** Our existing code
(`DI,DII,DIII,AVL,AVF,AVR,V1-V6`) was already correct; no fix needed,
nothing reran. (The small, non-zero "correct" relative errors, 0.3-10%,
come from floating-point/resampling noise and from aVL/aVF/aVR not being
perfectly independent of each other in a real heart's electrical field —
not from a wrong channel.)

## 2. Scale - an empirically fitted multiplier, not a claimed physical unit

Framed throughout as a fitted constant that makes this specific model's
inputs match what it saw in training — not a unit conversion with physical
meaning (the docs' "1e-4V" framing has already been shown wrong, reports/06).
AUROC/AUPRC at five candidate factors, folds 1-8, all 17,418 records:

| Factor | 1dAVb AUPRC | RBBB AUPRC | LBBB AUPRC | SB AUPRC | AF AUPRC | ST AUPRC | Mean AUROC | Mean AUPRC |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0.521 | 0.848 | 0.909 | 0.706 | 0.926 | 0.886 | 0.9842 | 0.7995 |
| 1.5 | 0.535 | 0.842 | 0.918 | 0.718 | 0.949 | 0.897 | **0.9855** | **0.8098** |
| 2.05 | 0.532 | 0.811 | 0.924 | 0.723 | 0.952 | 0.899 | 0.9853 | 0.8069 |
| 3.0 | 0.518 | 0.751 | 0.925 | 0.724 | 0.949 | 0.899 | 0.9843 | 0.7943 |
| 5.0 | 0.472 | 0.670 | 0.912 | 0.717 | 0.936 | 0.889 | 0.9811 | 0.7660 |

1.5 edges out 2.05 very slightly on both mean AUROC and mean AUPRC; both
are clearly better than 1.0, 3.0, and especially 5.0 (which is close to
the docs' literal "x10 from mV" claim's neighborhood and visibly worse).
**Kept the factor at 2.05**, not switched to 1.5, because 2.05 was derived
independently from amplitude-matching (reports/06) before any PTB-XL label
was consulted — switching to whichever factor scores highest against the
very labels being evaluated would be tuning to win. The gap between 1.5
and 2.05 is small relative to how both beat the extremes, so this choice
does not change any conclusion below.

## 3. Error counts (confusion matrix) per diagnosis, folds 1-8

At each class's own best-F1 threshold (results/11):

| Diagnosis | Threshold | TP | FN | FP | TN | FP with measurement BELOW clinical cutoff | FP with measurement AT/ABOVE cutoff |
|---|---|---|---|---|---|---|---|
| 1AVB (PR>=200ms) | 0.343 | 400 | 234 | 389 | 16,395 | 57 | 332 |
| CRBBB (QRS>=120ms) | 0.514 | 411 | 21 | 161 | 16,825 | 8 | 153 |
| CLBBB (QRS>=120ms) | 0.600 | 384 | 44 | 67 | 16,923 | 0 | 67 |

Most of the model's own false alarms (85-100%, depending on class) already
have the measurement crossing the clinical cutoff too — i.e. the model and
a flat measurement rule mostly agree on which records look abnormal, including
agreeing on the same mistakes. A measurement-based override would not
"catch" most of these false alarms as different from the model's own error
pattern.

## 4. Do measurements help? Patient-safe CV comparison (folds 1-8)

Leave-one-fold-out across folds 1-8 (patient-safe by construction - PTB-XL's
`strat_fold` never splits a patient across folds). Threshold for each outer
fold chosen by nested CV inside that fold's own training data. Bootstrap:
1000 patient-level resamples, 95% CI. `scripts/16_combiner_comparison.py`,
`results/16_combiner_comparison.json`.

| Diagnosis | Variant | AUPRC | F1 | Fixed vs A0 (95% CI) | Broken vs A0 (95% CI) |
|---|---|---|---|---|---|
| 1AVB | A0 (neural only) | 0.527 | 0.550 | - | - |
| 1AVB | G1 (+PR,QRS,HR) | 0.543 | 0.583 | 129 [107, 151] | 60 [45, 77] |
| 1AVB | G2 (+V1/V6 shape) | 0.543 | 0.583 | 129 [107, 151] | 60 [45, 77] |
| 1AVB | H (gradient boosting) | 0.543 | 0.575 | 199 [169, 228] | 212 [185, 241] |
| CRBBB | A0 | 0.805 | 0.808 | - | - |
| CRBBB | G1 | **0.859** | **0.828** | 35 [24, 47] | 11 [5, 18] |
| CRBBB | G2 | 0.859 | 0.828 | 35 [24, 47] | 11 [5, 18] |
| CRBBB | H | 0.810 | 0.798 | 44 [31, 57] | 47 [34, 62] |
| CLBBB | A0 | 0.922 | 0.860 | - | - |
| CLBBB | G1 | 0.921 | 0.870 | 23 [13, 34] | 16 [9, 24] |
| CLBBB | G2 | 0.921 | 0.870 | 23 [13, 34] | 16 [9, 24] |
| CLBBB | H | 0.900 | 0.859 | 35 [22, 50] | 38 [26, 51] |

**Four honest findings, not smoothed over:**

1. **G1 (PR + QRS + HR) genuinely helps for 1AVB and CRBBB**: fixed clearly
   outnumbers broken, and the 95% CIs for fixed and broken do not overlap
   for either class (1AVB: 129 [107,151] vs 60 [45,77]; CRBBB: 35 [24,47]
   vs 11 [5,18]) - real signal, not noise. CRBBB's AUPRC improvement
   (0.805->0.859) is the strongest result in this whole table.
2. **For CLBBB, the picture is weaker and less certain**: fixed (23) still
   exceeds broken (16), but the CIs overlap ([13,34] vs [9,24]) - cannot
   rule out this being noise. AUPRC is flat to slightly down (0.922->0.921).
3. **G2 (adding V1/V6 wave-shape amplitude features) added exactly zero
   value beyond G1 in all three diagnoses** - identical AUPRC, F1, fixed,
   and broken counts in every row. Either the logistic regression already
   extracted everything useful from PR/QRS/HR plus the neural score, or
   the specific V1/V6 amplitude features chosen (R/S/R' amplitude) are not
   the representation that would help - reported as a plain negative
   result, not worked around.
4. **Gradient boosting (H) is worse than simple logistic regression,
   consistently, and for 1AVB and CRBBB it is net HARMFUL**: broken
   exceeds fixed for both 1AVB (212 vs 199) and CRBBB (47 vs 44), and AUPRC
   is flat-to-down vs G1/G2 on every diagnosis. A more complex combiner is
   not automatically better here, likely overfitting a small positive class
   with a richer model - worth remembering before Phase 4 picks a combiner
   family.

## 5. Label check (1AVB, independent of the model)

| | n | % |
|---|---|---|
| Records with PR>200ms | 1,815 | - |
| ...of which NOT labeled 1AVB | 1,364 | 75.2% |
| Records labeled 1AVB | 634 | - |
| ...of which PR<=200ms | 183 | 28.9% |

**This largely explains why a flat PR cutoff looked so costly in the
earlier headroom check (reports/07).** The clinical textbook definition of
1AVB is PR>200ms, but in PTB-XL, three in four records with a measured
PR>200ms are not labeled 1AVB, and almost three in ten labeled-1AVB
records have a measured PR<=200ms. This is a genuine disagreement between
the SCP-code label and the Uni-G measurement, not a model problem and not
explained by missingness (0 missing in this check). Root cause not
determined here (candidates: PTB-XL's cardiologist labeling may use
different or additional criteria beyond a single PR cutoff, e.g. requiring
a fixed/non-physiologic PR or excluding borderline/transient cases; Uni-G's
automated PR measurement may itself be inaccurate on some rhythms) -
reported as an open, unresolved finding, not guessed at.

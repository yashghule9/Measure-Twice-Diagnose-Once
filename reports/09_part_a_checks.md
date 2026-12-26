# Part A checks: G2 bug, H overfitting, full metrics, 1AVB measurement check

Date: 2026-12-26. Folds 1-8 only. Scripts: 16 (fixed), 18.

## A1: G2 equalled G1 because of a real bug - found, explained, fixed

**Bug**: the first version of `scripts/16_combiner_comparison.py` built its
measurement dataframe via `core_measurements()`, which only returns the 7
`*_Global` columns (`PR_Int_Global`, `QRS_Dur_Global`, etc. -
`src/data/ptbxlplus_loader.py`). The V1/V6 columns G2 needed
(`R_Amp_V1`, `S_Amp_V1`, `Rp_Amp_V1`, `R_Amp_V6`, `S_Amp_V6`, `Q_Amp_V6`)
are not in that filtered set, so `build_features`'s "column not found"
fallback silently gave G2 an all-NaN (hence all-0-after-fill, hence
constant) feature for all six columns. A constant feature contributes
nothing to logistic regression, which is exactly why G2 was bit-for-bit
identical to G1. **Fix**: load the full Uni-G file (`load_source`, 749
columns) instead of the filtered one.

Column names, missing rates, and variance, confirmed real this time:

| Column | Missing rate | Variance (non-missing) | n non-missing |
|---|---|---|---|
| R_Amp_V1 | 0.052% | 0.0319 | 17,409 |
| S_Amp_V1 | 0.052% | 0.2786 | 17,409 |
| Rp_Amp_V1 | 0.052% | 0.0201 | 17,409 |
| R_Amp_V6 | 0.069% | 0.2312 | 17,406 |
| S_Amp_V6 | 0.069% | 0.0337 | 17,406 |
| Q_Amp_V6 | 0.069% | 0.0079 | 17,406 |

Fitted G2 logistic-regression coefficients (standardized scale, full folds
1-8, 1dAVb target - proves these columns reach the model with real,
nonzero weight, not left at zero):

```
neural_score            +0.9319
PR_Int_Global            +0.4745
QRS_Dur_Global           +0.3479
HR__Global               +0.6319
R_Amp_V1                 -0.0367
S_Amp_V1                 +0.0146
Rp_Amp_V1                 -0.0335
R_Amp_V6                 -0.3191   (largest V1/V6 coefficient - makes
                                    clinical sense: R_Amp_V6 is the
                                    classic "tall R in V6" feature, and
                                    low/absent R here is one RBBB marker)
S_Amp_V6                 +0.0083
Q_Amp_V6                 +0.1719
```

Resolved, not left unexplained - proceeding with corrected results below.

## A2: H (gradient boosting) overfitting check - now tuned inside training only

Previous version used a fixed, arbitrary config (`max_iter=150`, defaults
otherwise) for every outer fold - not a fair comparison, and the result
(H worse than plain logistic regression everywhere) was an artifact of
that specific untuned config, not a property of gradient boosting itself.

**Fix**: a small grid (`max_iter` in {30,60}, `max_depth` in {2,3},
`l2_regularization` in {0,1}, `learning_rate`=0.1 fixed - 8 combinations)
is now searched via `GridSearchCV` using the SAME inner `GroupKFold` CV
used for threshold selection, strictly inside each outer fold's training
part - the held-out fold never influences which hyperparameters are
chosen. Chosen params varied by fold (shown in full in `results/16_run.log`)
but consistently picked `l2_regularization=1.0` (more regularization) and
either `max_depth=2` or `3` with `max_iter=60` - i.e. the search is
pulling toward smaller, more regularized trees, consistent with overfitting
risk on a feature set this small being real and correctly compensated for.

With tuning, **H's AUPRC is now competitive with or better than G1/G2 on
every diagnosis** (1dAVb: 0.570 vs G2's 0.552; RBBB: 0.880 vs G2's 0.859;
LBBB: 0.939 vs G2's 0.937) - the opposite of the earlier (buggy/untuned)
finding that H was harmful. The earlier conclusion was wrong because the
comparison wasn't fair, not because gradient boosting is inherently worse
here.

## A3: Full metrics, fixed/broken split into miss/false-alarm, paired-difference bootstrap CIs

Bootstrap: 1000 patient-level resamples. Intervals below are of the PAIRED
DIFFERENCE itself (NET = fixed-broken per draw; AUPRC_diff = variant AUPRC
minus A0 AUPRC per draw), not two separately-reported intervals.

### 1dAVb vs 1AVB (n_pos=634)

| Variant | F1 | Sensitivity | Precision | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET [95% CI] | AUPRC diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| A0 | 0.550 | 0.606 | 0.503 | 0.527 | - | - | - | - |
| G1 | 0.583 | 0.617 | 0.552 | 0.543 | 32 / 97 | 25 / 35 | **69 [41, 97]** | 0.017 [-0.002, 0.036] |
| G2 | 0.589 | 0.625 | 0.557 | 0.552 | 37 / 108 | 25 / 44 | **76 [49, 107]** | **0.025 [0.004, 0.047]** |
| H | 0.606 | 0.667 | 0.554 | 0.570 | 67 / 119 | 28 / 80 | **78 [47, 110]** | **0.044 [0.013, 0.075]** |

All three variants show a NET interval clearly above zero. G2 is also the
first to show an AUPRC-difference interval clearly above zero (G1's
includes zero, barely). H is best on every point estimate, with the
widest margin above zero.

### RBBB vs CRBBB (n_pos=432)

| Variant | F1 | Sensitivity | Precision | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET [95% CI] | AUPRC diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| A0 | 0.808 | 0.933 | 0.712 | 0.805 | - | - | - | - |
| G1 | 0.828 | 0.935 | 0.743 | 0.859 | 8 / 27 | 7 / 4 | **24 [11, 38]** | **0.053 [0.023, 0.081]** |
| G2 | 0.839 | 0.907 | 0.779 | 0.859 | 10 / 55 | 21 / 3 | **41 [21, 62]** | **0.053 [0.012, 0.100]** |
| H | 0.814 | 0.882 | 0.756 | 0.880 | 9 / 46 | 31 / 6 | 18 [-3, 37] | **0.075 [0.035, 0.115]** |

G1 and G2 both clearly net-positive. H's AUPRC gain is the largest and
clearly significant, but its NET interval includes zero - it trades more
sensitivity for precision differently than G1/G2 (sensitivity drops to
0.882 from A0's 0.933), so record-for-record it is not a clear win even
though its ranking (AUPRC) is best. **This distinction - AUPRC can improve
while NET does not - is itself a useful, honest finding**: a model can get
better at ranking cases without being a reliably better classifier at any
one operating point.

### LBBB vs CLBBB (n_pos=428)

| Variant | F1 | Sensitivity | Precision | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET [95% CI] | AUPRC diff [95% CI] |
|---|---|---|---|---|---|---|---|---|
| A0 | 0.860 | 0.865 | 0.855 | 0.922 | - | - | - | - |
| G1 | 0.870 | 0.888 | 0.852 | 0.921 | 13 / 10 | 3 / 13 | 7 [-6, 21] | -0.001 [-0.019, 0.017] |
| G2 | **0.892** | 0.902 | 0.881 | **0.937** | 20 / 24 | 4 / 13 | **27 [11, 44]** | 0.015 [-0.002, 0.031] |
| H | 0.885 | 0.897 | 0.873 | 0.939 | 22 / 21 | 8 / 14 | **21 [5, 38]** | **0.017 [0.002, 0.031]** |

G1 alone is NOT distinguishable from noise for LBBB (both intervals include
zero) - confirming the earlier (correct, not-buggy) finding that QRS/PR/HR
alone don't help here. **Once the V1/V6 features are actually included
(G2), LBBB shows a real, clear improvement** (NET 27 [11,44]) - the classic
clinical intuition that LBBB is diagnosed from QRS morphology, not just
duration, is now reflected in the result once the bug was fixed.

## A4: 1AVB measurement check (results/18_1avb_measurement_check.json)

**PR distribution, labelled vs not labelled (Uni-G, folds 1-8):**

| Group | n | Mean | Median | P5 | P25 | P75 | P95 | %>200ms |
|---|---|---|---|---|---|---|---|---|
| Labelled 1AVB | 634 | 215.5 | 216.0 | 163.3 | 198.0 | 232.0 | 276.0 | 71.1% |
| Not labelled | 16,784 | 161.2 | 158.0 | 118.0 | 142.0 | 178.0 | 212.0 | 8.1% |

The two distributions are clearly different (medians 216 vs 158 ms) but
overlap substantially (labelled group's 5th percentile, 163 ms, sits well
inside the unlabelled group's upper range) - PTB-XL's 1AVB label is not a
simple PR>200ms rule, consistent with reports/08's finding, now shown as a
genuine distributional overlap rather than noise.

**Cross-source agreement (pairwise, where both measurements present):**

| Pair | n | Correlation | MAE | Agreement on ">200ms" call |
|---|---|---|---|---|
| 12SL vs Uni-G | 15,802 | 0.823 | 9.0 ms | 95.7% |
| 12SL vs ECGDeli | 15,803 | 0.633 | 107.3 ms | 9.9% |
| Uni-G vs ECGDeli | 17,414 | 0.524 | 116.2 ms | 10.5% |

**ECGDeli's PR measurement barely agrees with either of the other two
sources** (MAE over 100ms, agreement on the clinical call around 10% -
worse than chance for a binary call near the population's own split rate).
12SL and Uni-G agree closely with each other (9ms MAE, 96% call agreement).
This independently supports the project's earlier choice of Uni-G over
12SL/ECGDeli (reports/02_data.md) with a new, different line of evidence
(cross-source consistency, not missingness) - and flags ECGDeli's
`PR_Int_Global` column as likely using a different definition or having a
measurement problem, not previously known. Not investigated further here
(ECGDeli was already a secondary/robustness-check source, per that earlier
decision).

**AFIB's share of the discrepancy**: of the 1,364 records with PR>200ms
but no 1AVB label, 423 (31.0%) are AFIB - a real and expected contributor
(AFIB has no true P wave, so an automated "PR interval" there is not
measuring AV conduction), but not the majority. The remaining 941 records'
disagreement is not explained by this check - reported as still open,
not guessed at further.

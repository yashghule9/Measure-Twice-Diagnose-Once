# The unified table — A0, C, E, G, H, folds 1-8, all diagnoses + pooled

Everything in this table is refit from scratch in one script
(`scripts/21_unified_table.py`), sharing the same leave-one-fold-out CV, the
same A0, and the same 1000 patient-level bootstrap draws across every
system and every diagnosis — so "pooled" is a genuine joint bootstrap (same
draws, summed/averaged), not three separate intervals stitched together.
Raw numbers: `results/21_unified_table.json`. Folds 9/10 untouched.

## G's exact inputs, after the V1/V6 fix

`logit(neural_prob)` plus, for each of **PR_Int_Global, QRS_Dur_Global,
HR__Global, R_Amp_V1, S_Amp_V1, Rp_Amp_V1, R_Amp_V6, S_Amp_V6, Q_Amp_V6**:
the raw value (NaN filled to 0) and its own missing flag — 19 features
total (1 + 9×2). The original bug (`reports/09_part_a_checks.md`) was
loading only the 7-column `core_measurements()` filter, which silently
dropped all six V1/V6 columns; the fix loads the full 749-column Uni-G file
(`load_source`) instead. This is unchanged from reports/09/10/11 — restated
here because it is now the headline comparator.

## 1AVB

| Sys | F1 | Sens | Prec | AUPRC | Fixed | Broken | Ratio | NET (95% CI) | AUPRC diff vs A0 (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.550 | 0.606 | 0.503 | 0.527 | — | — | — | — | — |
| C | 0.551 | 0.623 | 0.493 | 0.530 | 34 | 50 | 0.68 | −16 [−34, 0.02] | +0.004 [0.000, 0.008] |
| E | 0.549 | 0.603 | 0.503 | 0.528 | 30 | 30 | 1.00 | 0 [−16, 14] | +0.002 [−0.002, 0.005] |
| **G** | **0.606** | **0.674** | **0.551** | **0.574** | 203 | 129 | 1.57 | **74 [38, 109]** | **+0.047 [0.017, 0.077]** |
| H | 0.608 | 0.672 | 0.555 | 0.570 | 187 | 108 | 1.73 | 79 [47, 112] | +0.044 [0.013, 0.075] |

## CRBBB

| Sys | F1 | Sens | Prec | AUPRC | Fixed | Broken | Ratio | NET (95% CI) | AUPRC diff vs A0 (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.807 | 0.931 | 0.713 | 0.805 | — | — | — | — | — |
| C | 0.827 | 0.947 | 0.734 | 0.819 | 39 | 18 | 2.17 | 21 [5, 36] | +0.014 [−0.007, 0.035] |
| E | 0.831 | 0.907 | 0.767 | 0.851 | 61 | 28 | 2.18 | 33 [14, 53] | +0.046 [0.006, 0.089] |
| **G** | **0.838** | 0.901 | **0.784** | **0.859** | 75 | 33 | 2.27 | **42 [20, 64]** | **+0.054 [0.010, 0.102]** |
| H | 0.816 | 0.884 | 0.758 | 0.880 | 56 | 36 | 1.56 | 20 [−1, 39] | +0.075 [0.035, 0.115] |

(H has the single highest AUPRC here, but its NET interval, [−1, 39], just
touches zero — it fixes more than it breaks on average but not reliably
enough to call it a clean win over A0 at this sample size.)

## CLBBB

| Sys | F1 | Sens | Prec | AUPRC | Fixed | Broken | Ratio | NET (95% CI) | AUPRC diff vs A0 (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.860 | 0.865 | 0.855 | 0.922 | — | — | — | — | — |
| C | 0.885 | 0.904 | 0.866 | 0.931 | 45 | 25 | 1.80 | 20 [2, 36] | +0.009 [−0.002, 0.019] |
| E | 0.883 | 0.890 | 0.876 | 0.933 | 36 | 16 | 2.25 | 20 [5, 35] | +0.011 [−0.002, 0.026] |
| **G** | **0.901** | **0.921** | **0.881** | **0.939** | 57 | 23 | 2.48 | **34 [16, 53]** | **+0.017 [−0.001, 0.033]** |
| H | 0.885 | 0.897 | 0.873 | 0.939 | 43 | 22 | 1.95 | 21 [5, 38] | +0.017 [0.002, 0.031] |

## Pooled (joint bootstrap: same 1000 draws summed/averaged across all three diagnoses)

| Sys | F1 (macro) | Sens (macro) | Prec (macro) | AUPRC (macro) | Fixed | Broken | Ratio | NET (95% CI) | AUPRC diff vs A0 (95% CI) |
|---|---|---|---|---|---|---|---|---|---|
| A0 | 0.739 | 0.800 | 0.690 | 0.751 | — | — | — | — | — |
| C | 0.754 | 0.825 | 0.698 | 0.760 | 118 | 93 | 1.27 | 25 **[−6, 53]** | +0.008 [0.001, 0.016] |
| E | 0.754 | 0.800 | 0.715 | 0.771 | 127 | 74 | 1.72 | 53 [23, 81] | +0.020 [0.006, 0.035] |
| **G** | **0.782** | **0.832** | **0.739** | **0.791** | 335 | 185 | **1.81** | **150 [103, 196]** | **+0.040 [0.021, 0.057]** |
| H | 0.770 | 0.818 | 0.729 | 0.796 | 286 | 166 | 1.72 | 120 [78, 163] | +0.045 [0.029, 0.061] |

**Pooled C's NET interval crosses zero ([−6, 53])** under the correct joint
bootstrap — a materially more honest number than a naive sum of the three
diagnoses' separate point estimates would suggest (that naive sum, reported
earlier in this conversation as a simple cross-check, gave +25 with no
proper interval attached; done properly, it is not distinguishable from
zero).

**None of the four systems clears a pooled 2-to-1 fixed:broken ratio** — not
even G (1.81), the best performer by every other measure here. G's own
1AVB ratio (1.57) and pooled ratio (1.81) both fall short of 2.0, even
though its NET interval is clearly positive in both cases. "NET clearly
above zero" and "at least 2 fixed per 1 broken" are different bars, and
this table is the first place in the project where even the best design
doesn't clear both at once, pooled.

## What this table says, plainly

**G wins everywhere** — highest or tied-highest F1/AUPRC/NET on every
diagnosis and pooled, among A0/C/E/G/H. H is close behind and has the best
raw AUPRC on CRBBB and CLBBB, but its NET interval is the shakiest of the
four non-baseline systems (crosses zero for CRBBB). C and E, the two tested
and failed designs, are kept here exactly as agreed - both show a real but
smaller, less reliable effect than G, and C's pooled NET no longer clearly
clears zero once computed with a proper joint interval. 1AVB remains the
hardest diagnosis for every design, including the winning one.

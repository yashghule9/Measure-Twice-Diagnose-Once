# System E — ontology-guided graded evidence (the one approved redesign)

Folds 1-8 only, same leave-one-fold-out + nested-threshold scheme as Phase 4.
Design committed before running: `configs/gate_v2.yaml`, `PAPER_NOTES.md`.
Code: `scripts/20_system_e.py`. Raw numbers: `results/20_system_e.json`. This
is the one redesign Parth approved after C failed and G won — no second
redesign follows this, pass or fail.

## Item 1 — sign check and raw counts (requested before anything else)

**The sign check: no bug.** Ratio = fixed_total / broken_total; NET =
fixed_total − broken_total. A ratio below 1 always means fixed < broken,
which always makes NET negative — the two numbers were already consistent
in the first Phase-4 report (C/1AVB: fixed 34, broken 50, ratio 0.68,
**NET = 34 − 50 = −16**, not positive). Re-verified directly from the raw
per-record counts below; no sign error found.

**Raw fixed/broken counts, every system, every diagnosis (Phase 4):**

| Diag | Sys | Fixed(miss/FA) | Fixed total | Broken(miss/FA) | Broken total | NET | Ratio |
|---|---|---|---|---|---|---|---|
| 1AVB | B | 87/71 | 158 | 46/814 | 860 | −702 | 0.18 |
| 1AVB | **C** | 16/18 | 34 | 5/45 | 50 | **−16** | **0.68** |
| 1AVB | D | 19/3 | 22 | 2/31 | 33 | −11 | 0.67 |
| 1AVB | E(Ph4-wrong-rule) | 18/19 | 37 | 8/43 | 51 | −14 | 0.73 |
| 1AVB | F | 7/19 | 26 | 7/16 | 23 | 3 | 1.13 |
| 1AVB | G | 37/108 | 145 | 25/44 | 69 | 76 | 2.10 |
| 1AVB | H | 67/119 | 186 | 28/80 | 108 | 78 | 1.72 |
| CRBBB | B | 15/77 | 92 | 83/45 | 128 | −36 | 0.72 |
| CRBBB | **C** | 14/25 | 39 | 7/11 | 18 | **21** | **2.17** |
| CRBBB | D | 2/1 | 3 | 4/4 | 8 | −5 | 0.38 |
| CRBBB | E(Ph4-wrong-rule) | 4/10 | 14 | 5/0 | 5 | 9 | 2.80 |
| CRBBB | F | 5/4 | 9 | 1/3 | 4 | 5 | 2.25 |
| CRBBB | G | 10/55 | 65 | 21/3 | 24 | 41 | 2.71 |
| CRBBB | H | 9/46 | 55 | 31/6 | 37 | 18 | 1.49 |
| CLBBB | B | 24/46 | 70 | 78/40 | 118 | −48 | 0.59 |
| CLBBB | **C** | 24/21 | 45 | 7/18 | 25 | **20** | **1.80** |
| CLBBB | D | 6/10 | 16 | 4/5 | 9 | 7 | 1.78 |
| CLBBB | E(Ph4-wrong-rule) | 9/12 | 21 | 6/6 | 12 | 9 | 1.75 |
| CLBBB | F | 0/3 | 3 | 2/0 | 2 | 1 | 1.50 |
| CLBBB | G | 20/24 | 44 | 4/13 | 17 | 27 | 2.59 |
| CLBBB | H | 22/21 | 43 | 8/14 | 22 | 21 | 1.95 |

**Pooled across the three diagnoses (sum of raw counts, Phase 4 systems):**

| Sys | Fixed total | Broken total | NET | Ratio |
|---|---|---|---|---|
| B | 320 | 1106 | −786 | 0.29 |
| **C** | 118 | 93 | **25** | **1.27** |
| D | 41 | 50 | −9 | 0.82 |
| E(Ph4) | 72 | 68 | 4 | 1.06 |
| F | 38 | 29 | 9 | 1.31 |
| G | 254 | 110 | 144 | 2.31 |
| H | 284 | 167 | 117 | 1.70 |

(C's *pooled* ratio, 1.27, looks better than any single diagnosis's ratio
because CRBBB's strong positive NET (+21) partly offsets 1AVB's strong
negative one (−16) when simply summed — which is exactly why the gate was
written to check **each diagnosis separately**, not only a pooled number:
a system that helps one diagnosis a lot and hurts another a lot would still
look passable pooled. 1AVB alone is unambiguous: 0.68, fails.)

## 5 lines on G2, H and the PR/1AVB label disagreement

1. **G2:** the first script silently used a 7-column filter (`core_measurements`) instead of the full 749-column file, so V1/V6 columns were all-NaN and G2 was identical to G1 by construction — real bug, root-caused, fixed.
2. After the fix, G2's V1/V6 coefficients are real and nonzero (e.g. `R_Amp_V6: -0.32`), and G2 genuinely differs from G1, helping most for CLBBB.
3. **H:** the first run used one fixed, untuned gradient-boosting config and looked worse than G1 everywhere, including net-harmful for two diagnoses.
4. Tuning H's hyperparameters inside each outer fold's own training part (never on the held-out fold) reversed that — H became competitive with or better than G1/G2 on every diagnosis.
5. **PR/1AVB:** 75.2%/28.9% of records disagree between the PR>200ms rule and the label; AFIB explains 31% of one direction (no true P wave to time), the rest remains unexplained — reported as unresolved, not guessed at.

## System E's design, as committed

Logistic regression on `[logit(neural_prob)] + one term per ontology-linked
measurement + one missing-flag per measurement]`. Linked measurements taken
verbatim from `kb/ontology/labels.csv`'s own description text:

| Diagnosis | Ontology-linked measurements | Reference values (median, non-missing, disease-negative, folds 1-8) |
|---|---|---|
| 1AVB | PR_Int_Global | PR = 158 ms |
| CRBBB | QRS_Dur_Global, R_Amp_V1, S_Amp_V1, Rp_Amp_V1, S_Amp_V6 | QRS=96ms, R_V1=0.126mV, S_V1=−0.777mV, R'_V1=0.0mV, S_V6=0.0mV |
| CLBBB | QRS_Dur_Global, R_Amp_V1, R_Amp_V6 | QRS=96ms, R_V1=0.130mV, R_V6=1.049mV |

Each measurement's own term is `coef * (value - reference) * (1 - missing)`
— exactly zero when missing, by construction, not just a small fitted
number. A separate `_missing` flag is also in the model.

**Caveat found while fitting:** only 4 of ~17,400 folds-1-8 records are
missing PR or QRS (the 12SL-vs-Uni-G missingness check from Phase 2 already
showed Uni-G's measurements are missing less than 0.4% of the time). With
so few missing examples, the `_missing` flag's own fitted coefficient is
poorly determined and swings to extreme values (e.g. CRBBB's
`QRS_Dur_Global_missing`: −10.9 log-odds, fit on essentially a handful of
records) — not a bug, but a sign this project cannot say anything reliable
about the *missingness* signal itself from this data, only that each
measurement's own evidence is correctly zeroed when absent.

## Results — A0, C (kept), E, G, E-wrong

| Diagnosis | Sys | F1 | Sens | Prec | AUPRC | NET (95% CI) |
|---|---|---|---|---|---|---|
| 1AVB | A0 | 0.550 | 0.606 | 0.503 | 0.527 | — |
| 1AVB | C | 0.551 | 0.623 | 0.493 | 0.530 | −16 [−34, 0.02] |
| 1AVB | **E** | 0.549 | 0.603 | 0.503 | 0.528 | **0 [−16, 14]** |
| 1AVB | G | 0.606 | 0.674 | 0.551 | 0.574 | 74 [38, 109] |
| 1AVB | E-wrong | 0.568 | 0.650 | 0.504 | 0.543 | 1 [−22, 24] |
| CRBBB | A0 | 0.807 | 0.931 | 0.713 | 0.805 | — |
| CRBBB | C | 0.827 | 0.947 | 0.734 | 0.819 | 21 [5, 36] |
| CRBBB | **E** | 0.831 | 0.907 | 0.767 | 0.851 | **33 [14, 53]** |
| CRBBB | G | 0.838 | 0.901 | 0.784 | 0.859 | 42 [20, 64] |
| CRBBB | E-wrong | 0.828 | 0.926 | 0.749 | 0.855 | 26 [10, 42] |
| CLBBB | A0 | 0.860 | 0.865 | 0.855 | 0.922 | — |
| CLBBB | C | 0.885 | 0.904 | 0.866 | 0.931 | 20 [2, 36] |
| CLBBB | **E** | 0.883 | 0.890 | 0.876 | 0.933 | **20 [5, 35]** |
| CLBBB | G | 0.901 | 0.921 | 0.881 | 0.939 | 34 [16, 53] |
| CLBBB | E-wrong | 0.873 | 0.874 | 0.872 | 0.921 | 12 [3, 22] |

## Gate v2 result

### E vs A0 (net>0, ratio≥2, macro F1 beats 95/100 shuffled)

| | 1AVB | CRBBB | CLBBB | Pooled |
|---|---|---|---|---|
| NET above zero | ✗ [−16,14] | ✓ [14,53] | ✓ [5,35] | ✓ [23,81] |
| Ratio ≥ 2.0 | ✗ (1.00) | ✓ (2.18) | ✓ (2.25) | ✗ (1.72) |
| **E vs A0 pass mark met** | **No** | **Yes** | **Yes** | **No** |

Macro F1 of E (0.754) beat **100 of 100** shuffled runs — this part passes
everywhere (shared across diagnoses, as in Phase 4).

### E vs G (AUPRC not worse by more than 0.01 — lower bound of the difference's CI ≥ −0.01)

| | 1AVB | CRBBB | CLBBB | Pooled |
|---|---|---|---|---|
| AUPRC(E) − AUPRC(G) | −0.046 [−0.075, −0.017] | −0.008 [−0.019, 0.002] | −0.006 [−0.019, 0.007] | −0.020 [−0.031, −0.009] |
| **Passes (lower bound ≥ −0.01)** | **No** | **No** (−0.019 < −0.01) | **No** (−0.019 < −0.01) | **No** |

E loses to G on AUPRC everywhere this gate looks, including at the
pre-committed 0.01 slack — clearly for 1AVB, and by a small margin that
still crosses the line for CRBBB and CLBBB once the bootstrap interval is
taken into account, not just the point estimate.

### E vs E-wrong (reported only, no threshold)

| | 1AVB | CRBBB | CLBBB | Pooled |
|---|---|---|---|---|
| AUPRC(E) − AUPRC(E-wrong) | −0.015 [−0.033, 0.003] | −0.003 [−0.021, 0.013] | **+0.012 [0.0001, 0.025]** | −0.002 [−0.012, 0.007] |

Only for **CLBBB** is E's own (correct) ontology-linked measurement set
significantly better than a deliberately wrong one (interval fully above
zero). For 1AVB and CRBBB the interval crosses zero — using the right link
instead of the wrong one does not show a statistically clear advantage in
this pilot, for those two diagnoses.

## Overall verdict

**`overall_pass_vs_A0 = False`. `overall_pass_vs_G = False`.**

E vs A0 improves on C's result (2 of 3 diagnoses now pass instead of 1 —
CRBBB and CLBBB both clear net-above-zero and ratio≥2; pooled NET is
positive, though pooled ratio, 1.72, still falls short) but 1AVB still
fails outright, and the pre-registered "every diagnosis and pooled" bar is
not met. E vs G is a clean loss everywhere the pre-committed 0.01 slack is
checked rigorously (not just by point estimate) — the plain linear model
on all raw measurements still generalises better than the ontology-filtered
one in this pilot.

Per the commitment in `configs/gate_v2.yaml` and `PAPER_NOTES.md`: this was
the one approved redesign, and no third design follows it. The honest
result to carry forward is that **neither the tree-based rules (C) nor the
ontology-guided graded evidence (E) beat a plain logistic regression on the
raw measurements (G) in this pilot**, on this classifier, on these three
diagnoses, on folds 1-8. The tree and the ontology-linked design both still
offer a different kind of explanation (`rules/rules.md`'s plain-English
rules, or E's per-measurement log-odds-vs-reference contributions) than G's
undifferentiated coefficient table - but accuracy does not currently favor
either over G.

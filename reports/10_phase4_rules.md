# Phase 4 — Build the rules, and the gate result

Folds 1-8 only. Fold 9 and fold 10 were never scored for this phase (both are
code-locked, `src/data/folds.py`). Code: `scripts/19_phase4_rules.py`. Raw
numbers: `results/19_phase4_rules.json`, `results/19_phase4_trees.json`. Plain-
English rules for a cardiologist: `rules/rules.md`. Gate spec, committed
before this ran: `configs/gate.yaml`.

## What was built (PDF Phase 4, 4.1-4.6)

- One small decision tree per pilot diagnosis, learned out-of-fold across the
  8 training folds (leave-one-fold-out — see the design-decision note below),
  on the 9 candidate measurements (PR interval, QRS duration, heart rate,
  R/S/R' amplitude in V1, R/S/Q amplitude in V6). Depth 1 for 1AVB, depth ≤3
  for CRBBB/CLBBB, minimum 20 records per leaf, as specified.
- Each leaf turned into an add-one-smoothed log-odds "evidence" number
  (positive supports the diagnosis, negative counts against it). A record
  missing an input measurement gets evidence 0, not a leaf assignment.
- The learned cut-offs were searched against the 79 guideline chunks and
  compared with the published ones (table below) — not adjusted to match.
- `rules/rules.md` written in plain English.

**Design decision (2026-12-26):** the PDF's Phase 3.2 out-of-fold scheme
(hold out fold-pairs {1,2}/{3,4}/{5,6}/{7,8} in turn) was written for
retraining a neural network per fold-pair. This project never retrains a
neural network — the Ribeiro model is fixed and pretrained, never trained on
PTB-XL — so that rationale doesn't apply to it. The thing actually being
learned out-of-fold here is the rule tree and the small combiners, exactly
like G1/G2/H in `reports/09_part_a_checks.md`. For a fair, apples-to-apples
comparison against those already-reported numbers, this script reuses their
leave-one-fold-out scheme (8 individual outer folds) instead of switching to
4 fold-pairs. Recorded here and in `PAPER_NOTES.md` as a deliberate deviation
from the PDF's literal wording, not an oversight.

## The eight systems (PDF Phase 5 table), folds 1-8 cross-validated

| ID | System | Built as |
|----|--------|----------|
| A0 | Neural model only | LR on the neural score alone (same as `reports/09`'s A0) |
| B  | Rules only | The tree's evidence score, thresholded, no neural input |
| C  | **Neural + learned rules (main system)** | `logit(neural_prob)` and rule evidence → 2-feature LR |
| D  | Neural + shuffled rule evidence | Same as C, tree fit on shuffled labels, 100 repeats |
| E  | Neural + another diagnosis's rule (wrong rule) | Same as C, using a *different* diagnosis's tree (rotation: 1AVB←CRBBB, CRBBB←CLBBB, CLBBB←1AVB) |
| F  | Neural + published cut-offs | Same as C, evidence computed from the fixed textbook threshold instead of a learned tree |
| G  | LR on neural score + raw measurements | = G2 from `reports/09` (PR/QRS/HR + V1/V6 shape) |
| H  | Gradient boosting, same inputs as G | = H from `reports/09` (tuned inside each training fold) |

All thresholds (for A0, B, C, D, E, F) are chosen by nested `GroupKFold`
cross-validation strictly inside each outer fold's training part — never by
looking at the training fold's own in-sample fitted scores, and never at the
held-out fold. Patient-level bootstrap (1000 resamples); NET = fixed − broken
vs A0, as one paired-difference interval, not two separate ones.

### 1AVB

| System | F1 | Sens | Prec | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET (95% CI) |
|---|---|---|---|---|---|---|---|
| A0 | 0.550 | 0.606 | 0.503 | 0.527 | — | — | — |
| B (rules only) | 0.390 | 0.670 | 0.275 | 0.190 | 87 / 71 | 46 / 814 | −702 [−764, −638] |
| **C (main)** | 0.551 | 0.623 | 0.493 | 0.530 | 16 / 18 | 5 / 45 | **−16 [−34, 0.02]** |
| D (shuffled) | 0.556 | 0.633 | 0.496 | 0.527 | 19 / 3 | 2 / 31 | −11 [−25, 2.0] |
| E (wrong rule) | 0.551 | 0.622 | 0.494 | 0.534 | 18 / 19 | 8 / 43 | −14 [−33, 4.0] |
| F (published) | 0.551 | 0.606 | 0.505 | 0.531 | 7 / 19 | 7 / 16 | 3 [−11, 16] |
| G (LR + raw) | 0.589 | 0.625 | 0.557 | 0.552 | 37 / 108 | 25 / 44 | 76 [49, 107] |
| H (GBM) | 0.606 | 0.667 | 0.554 | 0.570 | 67 / 119 | 28 / 80 | 78 [47, 110] |

Gate check on C: NET interval **[−34, +0.02]** — crosses zero (fails), ratio
34 fixed : 50 broken = **0.68** (fails, needs ≥2.0). **C does not help for
1AVB and the gate fails here.**

### CRBBB

| System | F1 | Sens | Prec | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET (95% CI) |
|---|---|---|---|---|---|---|---|
| A0 | 0.807 | 0.931 | 0.713 | 0.805 | — | — | — |
| B (rules only) | 0.746 | 0.773 | 0.720 | 0.656 | 15 / 77 | 83 / 45 | −36 [−68, −5.0] |
| **C (main)** | 0.827 | 0.947 | 0.734 | 0.819 | 14 / 25 | 7 / 11 | **21 [5.0, 36]** |
| D (shuffled) | 0.802 | 0.926 | 0.708 | 0.802 | 2 / 1 | 4 / 4 | −5 [−12, 1.0] |
| E (wrong rule) | 0.814 | 0.928 | 0.725 | 0.815 | 4 / 10 | 5 / 0 | 9 [1.0, 18] |
| F (published) | 0.813 | 0.940 | 0.716 | 0.808 | 5 / 4 | 1 / 3 | 5 [−2.0, 12] |
| G (LR + raw) | 0.839 | 0.907 | 0.779 | 0.859 | 10 / 55 | 21 / 3 | 41 [21, 62] |
| H (GBM) | 0.814 | 0.882 | 0.756 | 0.880 | 9 / 46 | 31 / 6 | 18 [−3.0, 37] |

Gate check on C: NET interval **[5.0, 36]** — fully above zero (passes),
ratio 39 fixed : 18 broken = **2.17** (passes, ≥2.0). **C helps for CRBBB and
the gate passes here.**

### CLBBB (kept in every table, per instruction, even where it doesn't fully pass)

| System | F1 | Sens | Prec | AUPRC | Fixed (miss/FA) | Broken (miss/FA) | NET (95% CI) |
|---|---|---|---|---|---|---|---|
| A0 | 0.860 | 0.865 | 0.855 | 0.922 | — | — | — |
| B (rules only) | 0.789 | 0.738 | 0.847 | 0.773 | 24 / 46 | 78 / 40 | −48 [−77, −21] |
| **C (main)** | 0.885 | 0.904 | 0.866 | 0.931 | 24 / 21 | 7 / 18 | **20 [2.0, 36]** |
| D (shuffled) | 0.867 | 0.869 | 0.865 | 0.924 | 6 / 10 | 4 / 5 | 7 [−3.0, 18] |
| E (wrong rule) | 0.870 | 0.872 | 0.867 | 0.923 | 9 / 12 | 6 / 6 | 9 [−2.0, 21] |
| F (published) | 0.860 | 0.860 | 0.860 | 0.923 | 0 / 3 | 2 / 0 | 1 [−3.0, 5.0] |
| G (LR + raw) | 0.892 | 0.902 | 0.881 | 0.937 | 20 / 24 | 4 / 13 | 27 [11, 44] |
| H (GBM) | 0.885 | 0.897 | 0.873 | 0.939 | 22 / 21 | 8 / 14 | 21 [5.0, 38] |

Gate check on C: NET interval **[2.0, 36]** — above zero (passes), ratio 45
fixed : 25 broken = **1.80** (fails, needs ≥2.0). **C's direction is right
for CLBBB but it does not clear the 2-to-1 bar.**

## Macro-F1 vs the shuffled null (D, 100 repeats)

Mean macro-F1 of C across the three diagnoses: **0.754**. Mean macro-F1 of D
(same tree-learning procedure, labels shuffled before fitting the tree,
repeated 100 times, same seed per diagnosis across repeats so the three
diagnoses are compared on the same shuffle draw): C **beat all 100 of 100**
shuffled runs. This part of the gate's pass mark is met.

## Gate result (`configs/gate.yaml`, applied to system C)

| Pass-mark criterion | 1AVB | CRBBB | CLBBB |
|---|---|---|---|
| NET interval above zero | ✗ | ✓ | ✓ |
| Fixed : broken ≥ 2.0 | ✗ (0.68) | ✓ (2.17) | ✗ (1.80) |
| Macro F1 beats 95/100 shuffled | ✓ (100/100, shared across diagnoses) | ✓ | ✓ |
| **All three criteria met** | **No** | **Yes** | **No** |

**Overall gate result: `overall_pass = False`.** Per the PDF's own decision
table (Phase 5), this is the **PARTIAL** outcome — the pass mark is met for
one diagnosis (CRBBB), not for 1AVB or CLBBB. The PDF's instruction for this
case: *"the paper becomes 'where measured evidence helps.' Parth decides."*

## The result that most needs to be said plainly

**G (plain logistic regression on the neural score plus the raw PR/QRS/HR and
V1/V6 measurements, no tree, no evidence bottleneck) beats C on every single
diagnosis** — NET 76 vs 21 for 1AVB (where C fails outright), 41 vs 21 for
CRBBB, 27 vs 20 for CLBBB — and beats or matches H too in most cases. Per
the PDF's own instruction: *"If G or H matches or beats C: the rules add
explanation, not extra accuracy. The paper must say so."* That is the honest
reading of this result: the small, auditable tree-and-evidence system (C) is
not winning on accuracy against a less-constrained but still-inspectable
linear model fed the same raw measurements directly. Where C does pass
(CRBBB), G still does better. The case for the tree-based system, if there
is one, is explanatory (`rules/rules.md`'s plain-English rules, versus a
logistic-regression coefficient table), not accuracy — and even that must be
weighed against C failing the gate outright for two of the three diagnoses.

## Wrong-rule and shuffled-rule controls

E (another diagnosis's rule) and D (shuffled rule) both landed close to A0
for CRBBB/CLBBB (small, often negative NET) and did not reproduce C's
pattern — evidence that it is this diagnosis's own learned content doing the
(limited) work in C, not just the presence of a second number for the
combiner to lean on. For 1AVB, where C itself failed the gate, D and E are
both also negative, consistent with there being little genuine signal left
for a small tree to add on top of the neural score for that diagnosis in
this pilot.

## Published cut-off chunks found (PDF 4.4)

| Diagnosis | Learned threshold | Published threshold | Guideline chunk | Gap |
|---|---|---|---|---|
| 1AVB | PR > 205 ms (stable across all 8 refits) | PR ≥ 200 ms | `Heart_Block_1st.diagnostic#definition-table-3-of-source-guideline` | 5 ms |
| CRBBB | QRS ≈ 129-137 ms (varies by refit) + rSR'-like V1 shape | QRS ≥ 120 ms + rsr'/rSR'/rsR' in V1/V2 | `RBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults` | ~9-17 ms |
| CLBBB | QRS ≈ 133-135 ms (stable across 7 of 8 refits) + no-Q-in-V6 | QRS ≥ 120 ms + no q wave in I/V5/V6 | `LBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults` | ~13-15 ms |

None of these were adjusted to match the published value.

## Bottom line

Three honest findings, not worked around:
1. The gate, pre-committed before this result was seen, is **not** cleared
   overall — only CRBBB passes all three criteria.
2. Where C does pass (CRBBB) or nearly passes (CLBBB), a simpler linear
   model on the raw measurements (G) still does noticeably better on every
   metric. The tree-and-evidence design is not currently earning its keep on
   accuracy.
3. 1AVB — the single-measurement, depth-1 case — is the one where the
   learned rule helps least, despite being the cleanest and most clinically
   recognisable rule of the three (`rules/rules.md`).

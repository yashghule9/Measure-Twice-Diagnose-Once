# Chapman diagnostics (post-hoc) — why it failed the way it did

Requested after `reports/15_chapman_external_test.md`'s result was already seen and
committed. **No refit, no rescoring, no new cut-offs, no change to any frozen
artifact.** The committed result stands unchanged: Ribeiro+G-lite(wave) is still a
FAILURE, ResNet+G-lite(wave) is still a net-SUCCESS that is a cut-off trade, not a
discrimination gain. This report only explains those numbers.

Numbers come from `results/49_chapman_diagnostics.json`, written by
`scripts/49_chapman_diagnostics.py`. That script re-verified the `frozen-v1.2`
checksums before running, and its item-6 breakdown was checked to sum back to the
exact `fixed_total`/`broken_total`/`net_point` already in `results/48_chapman_score.json`
— it matched exactly, confirming this is decomposition of the committed result, not a
new computation that could disagree with it. PTB-XL comparisons use folds 1-8 (or, for
label prevalence, all 10 folds of `ptbxl_database.csv` — never folds 9/10's held-out
test again).

Every finding below is labelled **PROVEN** (read directly from the data, or a
deterministic recomputation of already-frozen numbers) or **LIKELY CAUSE** (a
reasoned explanation for a proven fact, not itself independently confirmed — would
need further work, e.g. a controlled refit-on-Chapman ablation, which is out of scope
and not authorized by `configs/chapman_decision_rule.yaml`'s `not_included` clause).

## 1. Baseline: is A0's AUROC plausible on Chapman?

| Diagnosis | Ribeiro PTB-XL (f1-8) | Ribeiro Chapman | ResNet PTB-XL (f1-8) | ResNet Chapman |
|---|---|---|---|---|
| 1AVB  | 0.9636 | **0.9774** | 0.9613 | 0.9578 |
| CRBBB | 0.9963 | 0.9754 | 0.9919 | 0.9718 |
| CLBBB | 0.9978 | **0.9051** | 0.9978 | **0.8916** |

**PROVEN:** for 1AVB and CRBBB, A0's AUROC on Chapman is close to, or (for Ribeiro
1AVB) even above, its PTB-XL value — the raw classifiers still discriminate these two
diagnoses reasonably well on an unseen population. CLBBB is different: AUROC drops
from 0.998 to ~0.90–0.89 on both classifiers — a real, substantial discrimination loss
specific to one diagnosis.

**LIKELY CAUSE:** CLBBB's drop is consistent with the SNOMED mapping caveat already on
record (`final_test_plan.md`): Chapman's single LBBB code (164909002) bundles true
LBBB with LFBBB/LBBBB fascicular-block variants, which PTB-XL's CLBBB label does not.
Item 3 below shows Chapman's CLBBB-positive QRS is much narrower than PTB-XL's,
consistent with dilution by narrower-QRS variants — not independently confirmed
(would need per-record chart review), but it is the same caveat already written down,
now with supporting measurement evidence.

## 2. Signals: amplitude per lead and lead relationships

1,000-record random samples (seed 42) from Chapman's included set and from PTB-XL
folds 1-8, read raw (no model). `aVR = -(I+II)/2`, `aVL = I - II/2`, `aVF = II - I/2`
(the same Einthoven/Goldberger identities `scripts/13_lead_order_check.py` used to
prove PTB-XL's lead order originally).

| Lead | Chapman median (mV) | PTB-XL median (mV) |
|---|---|---|
| I   | 0.937 | 1.108 |
| II  | 1.181 | 1.131 |
| III | 0.927 | 0.989 |
| aVR | 0.976 | 1.011 |
| aVL | 0.732 | 0.912 |
| aVF | 0.929 | 0.907 |
| V1  | 1.293 | 1.297 |
| V2  | 2.335 | 2.091 |
| V3  | 2.462 | 2.130 |
| V4  | 2.689 | 2.208 |
| V5  | 2.396 | 1.905 |
| V6  | 1.852 | 1.450 |

Lead-identity check (reconstructed vs. recorded aVR/aVL/aVF), mean over the sample:

| | Chapman corr | Chapman rel. RMSE | PTB-XL corr | PTB-XL rel. RMSE |
|---|---|---|---|---|
| aVR | 0.9999 | 1.6% | 0.99999 | 0.4% |
| aVL | 0.9998 | 2.5% | 0.99998 | 0.5% |
| aVF | 0.9999 | 1.9% | 0.99999 | 0.5% |

**PROVEN:** the identities hold almost perfectly in both datasets — no lead-order or
polarity bug in either. **PROVEN:** Chapman's precordial leads (V2–V6) run
systematically 10–30% higher in peak-to-peak amplitude than PTB-XL's, while limb
leads I and aVL run lower; Chapman's reconstructed-vs-recorded relative RMSE
(1.6–2.5%) is also several times PTB-XL's (0.4–0.5%) — Chapman's signals are
measurably noisier.

**LIKELY CAUSE:** different acquisition hardware/gain calibration and/or population
between the two datasets. This does not by itself explain the G-lite failure (G-lite's
inputs are PR/QRS/HR, not amplitude), but it is independent evidence of a genuine
dataset/device shift, consistent with the measurement-distribution shift in item 3.

## 3. Measurements: PR/QRS/HR, labelled vs. unlabelled, vs. PTB-XL

Medians from the wave model's own `PR_Int_Global`/`QRS_Dur_Global` (ms), full included
sets (Chapman n=43,366; PTB-XL folds 1-8 n=17,418 — not a sample, these are already-
computed wave-model columns).

| Diagnosis (measure) | Chapman pos. median | Chapman neg. median | PTB-XL pos. median | PTB-XL neg. median |
|---|---|---|---|---|
| 1AVB (PR)   | 210 ms | 160 ms | 206 ms | 174 ms |
| CRBBB (QRS) | 163 ms | 118 ms | 172 ms | 120 ms |
| CLBBB (QRS) | 164 ms | 118 ms | 190 ms | 120 ms |

**PROVEN:** the expected clinical direction holds in both datasets for every
diagnosis — PR is longer in 1AVB-positive records, QRS is wider in RBBB/LBBB-positive
records, on Chapman and on PTB-XL alike. The rule's basic premise is not violated on
Chapman.

**PROVEN:** the datasets' baselines differ. Chapman's non-1AVB ("negative") PR median
is 160 ms vs. PTB-XL's 174 ms — 14 ms shorter — while the 1AVB-positive median is
almost the same (210 vs. 206 ms); the positive/negative *gap* is therefore larger on
Chapman (50 ms) than on PTB-XL (32 ms). Chapman's CLBBB-positive QRS median is 164 ms
vs. PTB-XL's 190 ms — 26 ms narrower — while both datasets' non-LBBB baseline QRS is
close (118 vs. 120 ms). CRBBB's gap is also somewhat smaller on Chapman (163 vs. 172
ms positive) but less dramatic than CLBBB's.

**LIKELY CAUSE** (connecting item 3 to item 6): G-lite(wave)'s logistic-regression
coefficients were fit once on PTB-XL folds 1-8's measurement scale. If Chapman's
underlying measurement distribution has genuinely shifted (shorter baseline PR,
narrower "LBBB" QRS) while the wave model remains similarly accurate, the *same*
fitted decision boundary will land in the wrong place on Chapman even though the
clinical direction is unchanged — a plausible mechanism for the broken-case counts in
item 6, not independently confirmed.

## 4. Exclusions: by reason and by diagnosis

| Reason | Total | 1AVB positives | CRBBB positives | CLBBB positives |
|---|---|---|---|---|
| flat_or_invalid_lead    | 1,697 | 16 | 1 | 1 |
| exact_duplicate_signal  |    87 |  1 | 3 | 1 |
| unreadable_file         |     2 |  0 | 0 | 0 |
| **Total**               | **1,786** | **17** | **4** | **2** |

(The 2 `unreadable_file` records' diagnosis is unknown — their header could not be
parsed at all, so no `Dx` field could be read.)

**PROVEN:** exclusion did **not** fall disproportionately on diagnosis-positive
records. Lost-vs-total rates: 1AVB 17/1,140 (1.49%), CRBBB 4/649 (0.62%), CLBBB
2/240 (0.83%) — all at or below the overall exclusion rate of 1,786/45,152 (3.96%).
Removing noisy/duplicate records did not preferentially remove cases of interest.

## 5. Labels: prevalence vs. PTB-XL

| Diagnosis | Chapman (included) | PTB-XL (all 10 folds) |
|---|---|---|
| 1AVB  | 1,123/43,366 (2.59%) | 793/21,799 (3.64%) |
| CRBBB |   645/43,366 (1.49%) | 541/21,799 (2.48%) |
| CLBBB |   238/43,366 (0.55%) | 536/21,799 (2.46%) |

**PROVEN:** Chapman's prevalence is lower than PTB-XL's for all three diagnoses, most
severely for CLBBB — 4.5x lower (0.55% vs. 2.46%). Lower prevalence mechanically lowers
the achievable AUPRC at matched discrimination (AUPRC, unlike AUROC, is
prevalence-sensitive) — part of why `reports/15`'s Chapman AUPRC numbers sit below
PTB-XL's even on diagnoses (1AVB, CRBBB) where AUROC above is comparable.

## 6. Where it failed: fixed/broken split into missed cases and false alarms

Recomputed from the identical frozen A0/G-lite(wave) predictions already used for the
committed score — decomposing each diagnosis's already-known `fixed_total`/
`broken_total`/`net_point` into which half is a missed-case effect and which half is a
false-alarm effect. (Cross-checked: sums match `results/48_chapman_score.json` exactly.)

| Classifier / Diagnosis | Fixed: miss→caught | Fixed: FA→removed | Broken: case→missed | Broken: new FA | Net |
|---|---|---|---|---|---|
| Ribeiro 1AVB  |  59 |  85 | 113 | 182 | **-151** |
| Ribeiro CRBBB |  22 | 101 |  44 |  54 | **25** |
| Ribeiro CLBBB |  16 |  24 |  10 |  40 | **-10** |
| ResNet 1AVB   | **0** | 302 | 105 |  17 | **180** |
| ResNet CRBBB  | **0** | 165 |  42 |  26 | **97** |
| ResNet CLBBB  |   6 |   4 |   1 |  81 | **-72** |

**PROVEN — the key finding:** for ResNet, G-lite(wave) caught **zero** previously-missed
1AVB or CRBBB cases. Its entire "fixed" count on both of its net-positive diagnoses is
false-alarm removal (302 and 165 cases respectively), bought at a real cost of 105 and
42 newly-missed true cases. This is not a framing choice — it is a hard count, and it
directly confirms (not just by inference from aggregate sensitivity/AUPRC) the
"sensitivity-for-specificity trade, not a discrimination gain" description already
used in `reports/15` for the ResNet result.

**PROVEN:** Ribeiro's 1AVB failure (net -151, the dominant term in the pooled -136
FAILURE) breaks almost twice as many cases (295: 113 missed + 182 new false alarms) as
it fixes (144: 59 caught + 85 removed) — and, unlike ResNet, it breaks in *both*
directions at once (new misses **and** new false alarms), rather than trading one for
the other.

## Likely causes, ranked by strength of evidence

1. **PROVEN**, not just likely: ResNet's net-positive diagnoses (1AVB, CRBBB) gain
   nothing from catching new cases — 100% of the gain is false-alarm suppression,
   at a real sensitivity cost. (Item 6.)
2. **PROVEN** fact, **LIKELY CAUSE** for the mechanism: PR/QRS measurement
   distributions genuinely differ between PTB-XL and Chapman (shorter baseline PR,
   narrower "LBBB" QRS) — plausibly why a PTB-XL-fit decision boundary places badly on
   Chapman, though the causal link to item 6's specific broken cases is reasoned, not
   independently verified. (Item 3.)
3. **PROVEN** fact, already-documented caveat: Chapman's LBBB SNOMED code bundles
   true LBBB with narrower-QRS fascicular-block variants, consistent with CLBBB's
   uniquely poor AUROC and QRS mismatch. (Items 1, 3.)
4. **RULED OUT** as an explanation: lead-order/polarity bugs (item 2) and uneven loss
   of positive cases through exclusion (item 4) both check out clean — neither is
   responsible for the result.

## Bottom line

The committed result is unchanged and is now better explained, not re-derived: Ribeiro
+G-lite(wave) fails because its PTB-XL-fit rule breaks more cases than it fixes, in
both directions, on a population whose baseline PR is shorter than PTB-XL's. ResNet
+G-lite(wave)'s pooled net gain is real in its own bootstrap sense, but is proven, at
the per-record level, to be a pure false-alarm-removal effect with zero new true
catches on its two net-positive diagnoses — the cut-off-trade framing already used in
`reports/15` was the right one.

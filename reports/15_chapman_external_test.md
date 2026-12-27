# Chapman-Shaoxing/Ningbo external test — full set, frozen-v1.2

Numbers in this report come from `results/48_chapman_score.json`, produced
by `scripts/48_chapman_score.py` run once against the frozen `frozen-v1.2`
artifacts (all 6 checksums re-verified before scoring) and
`results/46_chapman_predictions.csv` (the full-set measure-and-predict run,
43,366 included records). This is the full PhysioNet `ecg-arrhythmia`
1.0.0 release, **not** the earlier 4,447-record subset (rejected before
any score was seen — see `PAPER_NOTES.md`, "Not GO on the 4,447-record
subset"). Chapman has no Uni-G features, so only **A0** and
**G-lite(wave model)** exist here; C, E, G and H do not apply. Run once,
external-test-only, per `CLAUDE.md`'s standing rule — nothing here feeds
back into any cut-off, rule, or design choice.

**No patient ID.** Chapman's header carries no field distinct from the
record ID itself (confirmed for the full release too). All intervals
below are a **95% bootstrap CI by record** (1,000 draws, seed 42), not by
patient.

## Main result: Ribeiro + G-lite(wave) — FAILURE

**Pooled NET (Ribeiro, G-lite(wave) vs its own A0, all 43,366 included
Chapman records): net = -136, 95% CI [-190, -83].**

The interval is entirely **below** zero. By the plan's pre-stated
criterion (`final_test_plan.md`: "Failure: the pooled NET interval
includes zero and the point estimate is non-positive, or is entirely
below zero") this is a clean **FAILURE** — stated plainly, not worked
around, per `CLAUDE.md`. No retuning, no new cut-off, no retry: the
decision rule (`configs/chapman_decision_rule.yaml`) and `CLAUDE.md` both
rule that out, and the result is reported as a generalization failure
for this measurement tool, on this classifier, on this external data.

AUPRC fell on every one of the three diagnoses (1AVB: -0.128
[-0.151,-0.104]; CRBBB: -0.008 [-0.034,0.014], crosses zero; CLBBB: -0.006
[-0.024,0.014], crosses zero) and macro-F1 fell, interval entirely below
zero (-0.021 [-0.035,-0.009]). This is a consistent, not borderline,
decline across every metric — a real loss of discrimination on this
external population, not a cut-off artifact.

## Secondary result: ResNet + G-lite(wave) — SUCCESS by the net rule, but not a clean discrimination gain

**Pooled NET (ResNet, G-lite(wave) vs its own A0): net = 205, 95% CI
[152, 258]** — entirely above zero, numerically a SUCCESS by the same
rule.

This is reported honestly alongside two things that qualify it:
macro-F1 **fell**, interval entirely below zero (-0.011
[-0.019,-0.003]), and AUPRC improved on 1AVB (+0.025 [0.019,0.030]) but
**fell** on CRBBB (-0.011 [-0.023,-0.002]) and CLBBB (-0.015
[-0.030,-0.004]), both intervals entirely below zero. Sensitivity (macro)
fell from 0.641 to 0.595. Taken together with the matched-cut-offs check
below, this points the same way as the folds-9/10 ResNet result already
reported: **a cut-off effect — a sensitivity-for-specificity trade at
the chosen operating point — not a clean improvement in the ability to
rank true cases above false ones.**

## Every diagnosis, with harm flags, AUPRC, and matched cut-offs

**RIBEIRO**

| Diagnosis | n pos / 43,366 | A0 (F1/sens/spec/AUPRC) | G-lite(wave) (F1/sens/spec/AUPRC) | NET [95% CI] |
|---|---|---|---|---|
| 1AVB | 1,123 | .691/.630/.995/.743 | .625/.581/.993/.615 | **-151** [-192,-114] — harm: sens -0.048, F1 -0.066 |
| CRBBB | 645 | .470/.780/.977/.345 | .465/.746/.978/.337 | 25 [-4,52] — harm: sens -0.034, F1 -0.006 |
| CLBBB | 238 | .339/.357/.996/.200 | .347/.382/.995/.195 | **-10** [-28,9] — harm: net negative |

**RESNET**

| Diagnosis | n pos / 43,366 | A0 (F1/sens/spec/AUPRC) | G-lite(wave) (F1/sens/spec/AUPRC) | NET [95% CI] |
|---|---|---|---|---|
| 1AVB | 1,123 | .530/.624/.981/.452 | .528/.531/.987/.477 | 180 [139,222] — harm: sens -0.093, F1 -0.002 |
| CRBBB | 645 | .460/.874/.971/.318 | .459/.809/.974/.307 | 97 [65,125] — harm: sens -0.065, F1 -0.000 |
| CLBBB | 238 | .361/.424/.995/.200 | .331/.445/.993/.185 | **-72** [-91,-53] — harm: F1 -0.031, net negative |

A possible-harm flag (sensitivity, F1, or net down vs A0) fires on every
diagnosis, both classifiers — the same pattern already seen on folds
9/10, now showing up more strongly on Ribeiro's main diagnosis (1AVB) and
on CLBBB for both classifiers.

**Matched cut-offs (cut-offs matched on development data — same
terminology as `reports/14`; Chapman's own sensitivity at that threshold
does not match the development value exactly):**

| Diagnosis | Classifier | A0 sens (Chapman) | G-lite matched to (fit, folds 1-8) | FA removed vs A0 | real cases lost vs A0 |
|---|---|---|---|---|---|
| 1AVB | Ribeiro | 0.630 | 0.631 | -3 | 155 |
| CRBBB | Ribeiro | 0.780 | 0.954 | -70 | -18 |
| CLBBB | Ribeiro | 0.357 | 0.857 | -14 | -4 |
| 1AVB | ResNet | 0.624 | 0.677 | 79 | 5 |
| CRBBB | ResNet | 0.874 | 0.947 | 97 | 28 |
| CLBBB | ResNet | 0.424 | 0.883 | -7 | 12 |

**Pooled totals, cut-offs matched on development data (95% CI):**

| | Ribeiro | ResNet |
|---|---|---|
| False alarms removed vs A0 | **-87** [-128, -47] | 169 [132, 208] |
| Real cases lost vs A0 | **133** [101, 172] | 45 [29, 62] |
| Specificity (macro) | 0.988 [0.988, 0.989] | 0.983 [0.983, 0.984] |
| Precision (macro) | 0.453 [0.430, 0.475] | 0.361 [0.339, 0.381] |

Ribeiro's matched-cut-offs result confirms the main failure rather than
softening it: at the sensitivity G-lite(wave) reached on development
data, it produces **more** false alarms (not fewer — the interval is
entirely negative) and misses substantially **more** real cases (133
[101,172] more than A0, entirely positive). ResNet's matched-cut-offs
result shows the trade stated above directly: fewer false alarms (169
[132,208]) bought at the cost of more missed real cases (45 [29,62]) —
a trade, not a free improvement.

## Bottom line

The pre-specified main test (Ribeiro + G-lite) **fails** on this external
population: worse net outcomes, worse AUPRC on every diagnosis, worse
macro-F1, and worse false-alarm *and* miss rates at a cut-off matched to
development data. This is the honest result and is reported as a
generalization failure, per `CLAUDE.md`'s "report bad results too" —
not retried, not retuned, per `configs/chapman_decision_rule.yaml`'s
`not_included` clause and `final_test_plan.md`'s standing Chapman-is-
external-test-only rule.

The secondary test (ResNet + G-lite) numerically clears the same net
rule, but the supporting metrics (AUPRC, macro-F1, matched-cut-offs real
cases lost) show it as a sensitivity-for-specificity trade at the chosen
threshold, not a demonstrated improvement in the classifier-plus-rule
system's ability to rank cases correctly on this external population.

Both results stand as scored. No further Chapman run is planned.

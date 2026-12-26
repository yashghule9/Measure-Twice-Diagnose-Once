# Final test plan (folds 9+10, then Chapman)

**Not run. This is the plan, written and committed before any of it is
executed** — same discipline as `configs/gate.yaml` and `configs/gate_v2.yaml`:
the numbers here are fixed first, the test happens once, after.

Folds 9 and 10 are both still locked in code (`src/data/folds.py`,
`Fold9LockedError`/`Fold10LockedError`). Nothing in this document unlocks
them. This plan only takes effect after Parth gives written go-ahead.

## What is being tested, and what is not

**Main comparison: G against A0.** Per the accepted result
(`reports/11_system_e.md`, `reports/12_unified_table.md`), G - a plain
logistic regression on the neural score plus all raw measurements - is the
one design that beat its baseline (A0) and was not itself beaten by a
simpler or more constrained alternative. The final test exists to confirm
(or fail to confirm) that result on data neither G nor anything else has
ever touched.

**H, C and E are secondary.** They are carried into the final test and
reported with the same rigor, but the pass/fail decision below is about G
vs A0 only. C and E already failed their own folds-1-8 gates
(`reports/10_phase4_rules.md`, `reports/11_system_e.md`) and are not being
given a second chance here - they are reported for completeness and honesty
("report bad results too"), not re-evaluated as if undecided.

## Freezing procedure (before folds 9/10 are unlocked)

Every system fit so far used leave-one-fold-out across folds 1-8 (8
different per-fold model instances, used only to produce out-of-fold
predictions on folds 1-8 themselves). None of those 8 instances is used on
folds 9/10. Instead, for each system, **one final model is fit once, using
all of folds 1-8 together**, exactly mirroring the ResNet proposal's "final
model" step (`reports/13_resnet_proposal.md`, PDF 3.3):

| System | What gets refit on all of folds 1-8 | Hyperparameters |
|---|---|---|
| A0 | Logistic regression, neural score only | None to choose |
| G | Logistic regression, neural score + 9 raw measurements (exact inputs: `results/21_unified_table.json`'s `G_exact_inputs`) | None to choose |
| H | Gradient boosting, same inputs as G | Fixed in advance to the single most common (modal) hyperparameter combination across the 8 per-fold grid searches already run (`results/19_phase4_rules.json` / `results/21_unified_table.json`) - not re-searched on folds 9/10 |
| C | Small decision tree (depth 1 for 1AVB, depth ≤3 for CRBBB/CLBBB, min 20/leaf) + 2-feature combiner | Same fixed depth/min-leaf as Phase 4 - not re-searched |
| E | Logistic regression, neural score + ontology-linked measurements only | Reference values recomputed from all of folds 1-8 (same definition as `configs/gate_v2.yaml`), not from folds 9/10 |

Each system's decision threshold is also fixed once this way (nested
`GroupKFold` inside folds 1-8, same procedure as every CV step so far) -
never re-chosen on folds 9 or 10.

This freezing step itself only touches folds 1-8 and can be done, and its
code committed, **before** folds 9/10 are unlocked - exactly the "Finish
tasks... using folds 1 to 8 only. Then freeze the code and settings" order
PDF 7.5 describes.

## The one-shot test

1. Unlock folds 9 and 10 (`allow_fold9=True, allow_fold10=True` - a single,
   explicit, logged change to how the data is read, not a change to any
   model).
2. Score the five frozen systems (A0, C, E, G, H) on folds 9+10 **combined**,
   once. Also report fold 9 and fold 10 **separately** (configs/gate.yaml's
   existing commitment), so a difference between the two final-test folds
   is visible rather than averaged away.
3. For G vs A0: AUPRC, F1, sensitivity, precision; fixed/broken counts and
   NET with a patient-level 95% bootstrap interval (2,000 resamples, per
   `configs/gate.yaml`'s original pilot spec); per diagnosis and pooled.
4. Repeat all of the above, unchanged in method, for the **second
   classifier** (the ResNet, `reports/13_resnet_proposal.md` - if and when
   Parth approves training it). If the ResNet is not trained before this
   test is run, the final test proceeds with the Ribeiro model alone and
   says so plainly, rather than waiting indefinitely.
5. Save 10 fixed and 10 broken example records (measurement, rule/ontology
   evidence, neural score, final score) for G vs A0, per diagnosis - same
   as the original Phase 5 spec (PDF 5.6) - so a reviewer can look at actual
   cases, not only aggregate numbers.

No threshold, weight, or hyperparameter is touched after folds 9/10 are
unlocked. If a bug is found during scoring, the fix is made, the whole
freeze-and-score procedure is redone from folds 1-8, and that is recorded as
a new attempt with its own date - not patched quietly inside the first one.

## Success and failure, stated in advance

**Success (G vs A0, per diagnosis):** the patient-level 95% NET interval is
entirely above zero, **and** fixed-to-broken ratio is at least 2-to-1,
**and** AUPRC(G) − AUPRC(A0)'s 95% interval is entirely above zero. A
diagnosis is **confirmed** if all three hold on folds 9+10 combined.

**Overall success:** at least 2 of the 3 diagnoses are confirmed, **and**
neither of the 2 is a diagnosis that already looked weakest in the folds-1-8
work (1AVB is already known to be the hardest case for every design tried
so far - `reports/10`, `reports/11`, `reports/12` - so confirming only 1AVB
while CRBBB and CLBBB fail would not count as overall success, even though
it is numerically "1 of 3", because it would mean the final test disagreed
with every folds-1-8 result in the opposite direction expected).

**Partial:** 1 of 3 confirmed (and it is CRBBB or CLBBB, the two diagnoses
where G already showed a real effect in folds 1-8), or results point the
same direction as folds 1-8 but an interval marginally crosses zero (e.g.
ratio between 1.5 and 2.0). Reported as "folds-1-8 result holds directionally
but is not confirmed at the pre-registered bar," not rounded up to success.

**Failure:** 0 of 3 confirmed, or a diagnosis that passed clearly in folds
1-8 (CRBBB, CLBBB) now shows a NET interval crossing zero or below it on
folds 9+10. This would mean the folds-1-8 result did not generalize, and
is reported as such without qualification - this is the scenario the
project's "report bad results too" rule exists for.

**H/C/E are reported, not scored against a pass mark here** - their numbers
go in the same table, described plainly (e.g. "C again underperforms G,
consistent with folds 1-8"), since they already failed their own gates and
this test is not a second chance for them.

## Then: Chapman-Shaoxing, everything frozen

Only after the folds-9+10 test is scored and reported:

1. Tag the commit `frozen-v1` (PDF 7.5) - code and settings do not change
   after this point for the Chapman run.
2. Choose a measurement tool for Chapman (PTB-XL+ does not cover it -
   `NeuroKit2` is the PDF's own suggestion, PDF 7.6) and report its
   agreement with the PTB-XL+ measurements it is meant to approximate,
   before trusting it on Chapman.
3. Exclude any Chapman record that overlaps the Ribeiro model's own
   training data (already confirmed no overlap exists, `reports/04`) and
   any record used to build the measurement tool itself, if applicable.
4. Run the frozen systems once, no retraining, no threshold changes,
   exactly as scored on folds 9+10.
5. Chapman is reported as an **external test only** - CLAUDE.md's standing
   rule. It does not feed back into any design choice, cut-off, or rule,
   regardless of what it shows. A bad Chapman result is reported as a
   generalization failure, not as a reason to retune anything retroactively.

## What this plan deliberately does not include

- No new rule or combiner design (C and E's "no third design" commitment,
  `PAPER_NOTES.md`, still holds - this plan tests existing designs, it does
  not propose new ones).
- No re-tuning of H's hyperparameters on folds 9/10 or Chapman.
- No changing the success/failure bar after seeing any result from folds
  9/10 or Chapman.

# Final test plan (folds 9+10, then Chapman)

**Not run. This is the plan, written and committed before any of it is
executed** — same discipline as `configs/gate.yaml` and `configs/gate_v2.yaml`:
the numbers here are fixed first, the test happens once, after.

Folds 9 and 10 are both still locked in code (`src/data/folds.py`,
`Fold9LockedError`/`Fold10LockedError`). Nothing in this document unlocks
them. This plan only takes effect after Parth gives written go-ahead.

## What is being tested, and what is not

**Main test, stated plainly: Ribeiro, G against A0, pooled NET, folds 9 and
10 combined.** This is the one number the final test is scored against.
**Everything else in this plan is secondary, and is reported whatever the
result is** - the ResNet, H, C, E, G-lite(wave model), fold 9 and fold 10
reported separately, the 10 saved example records - none of it is withheld,
reframed, or re-run if it looks weak. "Secondary" means not gating pass/
fail, not means optional to report.

**Main comparison: G against A0.** Per the accepted result
(`reports/11_system_e.md`, `reports/12_unified_table.md`), G - a plain
logistic regression on the neural score plus all raw measurements - is the
one design that beat its baseline (A0) and was not itself beaten by a
simpler or more constrained alternative. The final test exists to confirm
(or fail to confirm) that result on data neither G nor anything else has
ever touched.

**Main classifier: the pretrained Ribeiro et al. 2020 DNN.** Every result in
this plan and in `reports/10`-`12` is built on it. The 1D ResNet
(`reports/13_resnet_proposal.md`, trained on folds 1-8 with Parth's approval)
is the **second, supporting classifier** - trained from scratch on this
project's own data, reported beside Ribeiro with the same A0/C/E/G/H
comparison, but it does not replace Ribeiro as the main result. Where the two
disagree, Ribeiro's numbers are what this plan's pass/fail bar is read
against; the ResNet's numbers are reported for completeness, same spirit as
H, C and E below.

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

## Direct comparisons: G against C, E and H (folds 1-8, both classifiers)

The tables so far only ever compared each system to A0 (no measurements).
This section asks the more direct question: is G actually better than the
other measurement-based designs, not just better than no measurements at
all? Same leave-one-fold-out nested CV, same 1000-draw patient-level
bootstrap, same already-fitted systems - only the reference point changes
from A0 to C/E/H (`scripts/30_direct_comparisons.py`,
`results/30_direct_comparisons.json`). Pooled, folds 1-8:

| Comparison | Ribeiro: NET [95% CI] | Ribeiro: AUPRC diff [95% CI] | ResNet: NET [95% CI] | ResNet: AUPRC diff [95% CI] |
|---|---|---|---|---|
| G vs C | **125 [83, 169]** | **+0.031 [0.013, 0.049]** | −3 [−40, 34] | −0.004 [−0.016, 0.007] |
| G vs E | **97 [57, 137]** | **+0.020 [0.009, 0.031]** | 8 [−20, 35] | **+0.008 [0.002, 0.014]** |
| G vs H | 30 [−5, 66] | −0.005 [−0.018, 0.008] | 13 [−20, 43] | −0.002 [−0.015, 0.010] |

**"Simple is best" only where these intervals actually support it.** On
Ribeiro, G is clearly, convincingly better than both C and E - both the
NET and AUPRC-diff intervals sit entirely above zero. G vs H on Ribeiro is
**not** distinguishable from zero on either measure - the two are
statistically tied here, so "G beats H" is not a claim this data supports,
only "G is not worse than H, and is simpler." On the ResNet, none of the
three comparisons clears zero on NET; only G vs E's AUPRC difference does,
narrowly. So on the ResNet, "simple is best" is not yet supported by a
direct pairwise comparison either - consistent with the weaker, noisier
picture the ResNet shows throughout this plan's background section above.

## The one-shot test

1. Unlock folds 9 and 10 (`allow_fold9=True, allow_fold10=True` - a single,
   explicit, logged change to how the data is read, not a change to any
   model).
2. Score the five frozen systems (A0, C, E, G, H) on folds 9+10 **combined**,
   once. Also report fold 9 and fold 10 **separately** (configs/gate.yaml's
   existing commitment), so a difference between the two final-test folds
   is visible rather than averaged away. **G-lite fit on the wave model's
   own measurements** (the same-tool system from
   `results/25_same_tool_and_bias.json` - PR, QRS, heart rate, no V1/V6) is
   also scored on folds 9+10, unchanged, since it is the one carried to
   Chapman - reporting it here first means its folds-9+10 behavior is known
   before Chapman is ever touched.
3. For G vs A0: AUPRC, F1, sensitivity, precision; fixed/broken counts and
   NET with a patient-level 95% bootstrap interval (2,000 resamples, per
   `configs/gate.yaml`'s original pilot spec); per diagnosis and pooled.
4. Repeat all of the above, unchanged in method, for the **second
   classifier** (the ResNet, `reports/13_resnet_proposal.md`, trained per
   `configs/resnet.yaml` - training is now complete,
   `results/23_resnet_training.json`).

   **The ResNet's folds-1-8 comparison is already done**
   (`scripts/29_resnet_comparison.py`, `results/29_resnet_comparison.json`)
   - this is background only, not the folds-9+10 final test itself, which
   still waits on the same go-ahead as the rest of this plan. Validation
   data for every one of the 4 CV splits came only from the six training
   folds, never the held-out pair (the script's own patient-overlap
   assertion held for all 4 splits). Bare-classifier AUROC/AUPRC/F1 are
   close to Ribeiro's on all three diagnoses, neither uniformly ahead.
   Pooled NET(G vs the ResNet's own A0) = 53, 95% CI [21, 85] - entirely
   above zero, same direction as Ribeiro's folds-1-8 result (150 [103,196])
   - the correction survives a second, independently-trained classifier.
   C, E and H are also above zero on the ResNet (56 [18,95], 45 [14,74], 40
   [7,75]). **G-lite(wave model), same-tool, on the ResNet = 0, 95% CI
   [−26, 28] - includes zero**, unlike on Ribeiro's folds 1-8 (79 [41,119]);
   no single diagnosis clears zero either (1AVB −13 [−30,4], CRBBB 12
   [−1,25], CLBBB 1 [−13,16]). Reported plainly: G's correction effect
   replicates on a second classifier, G-lite's does not - this does not
   change which version of G-lite reaches Chapman (the same-tool fit on
   Ribeiro's folds-1-8 result, per `configs/chapman_decision_rule.yaml`,
   which is about the Ribeiro-paired pipeline, not the ResNet).
5. Save 10 fixed and 10 broken example records (measurement, rule/ontology
   evidence, neural score, final score) for G vs A0, per diagnosis - same
   as the original Phase 5 spec (PDF 5.6) - so a reviewer can look at actual
   cases, not only aggregate numbers.

No threshold, weight, or hyperparameter is touched after folds 9/10 are
unlocked. If a bug is found during scoring, the fix is made, the whole
freeze-and-score procedure is redone from folds 1-8, and that is recorded as
a new attempt with its own date - not patched quietly inside the first one.

### What counts as a real bug after the freeze

**A real bug** is a mistake in the code that makes it do something other
than what this plan says - a wrong column read, a fold leaking into the
wrong split, a threshold taken from the wrong place, a crash, a row
silently dropped, patient ids colliding across fit/test. Anything the
dress rehearsal below is built to catch (row counts, patient overlap,
missingness counts, threshold sanity) falls in this category if it shows
up for real. Fixing one of these is mandatory, not optional, and does not
need a second go-ahead - it is restoring the plan, not changing it.

**Not a real bug:** a result this plan didn't expect or didn't want - a
crossing-zero interval, G losing to H on some slice, the ResNet
disagreeing with Ribeiro, Chapman showing no gain. None of these are fixed
by changing code; they are the test working as intended and are reported
as stated in "Report bad results too" (CLAUDE.md).

**Both versions are reported if a real bug is found and fixed after
folds 9/10 are already unlocked** - the before-fix numbers (labeled as
having had the bug) and the after-fix numbers (labeled as the corrected,
final result), not just the fixed one with the earlier one erased. This
makes a fix visible as a fix, not as a second, unexplained attempt at the
same test.

## Success and failure, stated in advance

**Main success criterion: pooled NET of G vs A0 has a 95% interval entirely
above zero**, on folds 9+10 combined (the same joint-bootstrap method as
`reports/12_unified_table.md`). This is the one bar the final test is
scored against. On folds 1-8, G already clears it: pooled NET = 150
[103, 196].

**Reported alongside, not gating:**
- Pooled AUPRC(G) − AUPRC(A0), 95% interval (folds 1-8: +0.040 [0.021, 0.057]).
- Pooled fixed-to-broken ratio (folds 1-8: **1.81**, not 2.0). Stated plainly:
  the 2-to-1 ratio was the original go/no-go gate's pass mark
  (`configs/gate.yaml`, written for Phase 5's pilot go/no-go decision, before
  G existed as a design) - it is **not** being re-imposed here as a second
  pass/fail bar for the final test. G's pooled NET interval is clearly
  positive on folds 1-8 even though its ratio falls short of that older
  2-to-1 mark; the final test's main criterion is the NET interval, with the
  ratio and the AUPRC difference reported for context, not as additional
  conditions for success.
- Each diagnosis's own NET interval, ratio and AUPRC difference, individually
  (same table layout as `reports/12_unified_table.md`), so a reviewer can see
  whether any one diagnosis drives or undercuts the pooled result.

**Success:** pooled NET(G vs A0) 95% interval is entirely above zero on
folds 9+10.

**Partial:** the pooled point estimate is positive and points the same
direction as folds 1-8, but the 95% interval includes zero.

**Failure:** the pooled NET interval includes zero and the point estimate is
non-positive, or is entirely below zero. This would mean the folds-1-8
result did not generalize, and is reported as such without qualification -
this is the scenario the project's "report bad results too" rule exists for.

1AVB is already known to be the hardest diagnosis for every design tried so
far (`reports/10`, `reports/11`, `reports/12`); its own interval is reported
per-diagnosis regardless of the pooled outcome, but a weak or crossing-zero
1AVB result alone does not override a positive pooled result, since the main
criterion is pooled, not per-diagnosis.

**H/C/E are reported, not scored against a pass mark here** - their numbers
go in the same table, described plainly (e.g. "C again underperforms G,
consistent with folds 1-8"), since they already failed their own gates and
this test is not a second chance for them.

## Expected precision - stated in advance

A crossing-zero interval on the ResNet or G-lite specifically should not be
mistaken for a real reversal, for the reason given below.

Folds 9+10 combined are about **4,381 records** (fold 9: 2,183; fold 10:
2,198) - roughly a quarter the size of the 17,418-record folds-1-8 pool
every CV number elsewhere in this plan is drawn from. A narrower test set
gives a wider bootstrap interval for the exact same underlying effect,
nothing more. This is not a guess: the dress rehearsal below
(`results/31_final_test_rehearsal.json`) tests exactly this, on a
same-sized slice (4,349 records, folds 7+8) drawn from the same population
where the full-folds-1-8 numbers are already known. Pooled G NET there is
31 [6, 54] - still above zero, but far narrower and closer to crossing it
than the full-data 150 [103, 196] - and the ResNet's pooled G NET on that
same slice is 12 [−5, 28], crossing zero, even though its full-folds-1-8
number (53 [21, 85]) does not. **Expect the same pattern on the real folds
9+10 test**: the ResNet's and G-lite(wave model)'s intervals may include
zero there even if the underlying effect is the same size as on folds 1-8,
simply because the test set is smaller - a crossing-zero interval for
either of those two specifically is not, by itself, evidence the effect
reversed or disappeared, and will be reported with this caveat attached,
not treated as a fresh negative finding.

## Then: Chapman-Shaoxing, everything frozen

**Main external test: Ribeiro + G-lite(wave model).** This is the one
Chapman result this plan is built to produce - same-tool-fit, unchanged,
per the decision rule below. **ResNet + G-lite(wave model) is also
reported on Chapman, for completeness, same spirit as everywhere else in
this plan - but no gain is expected from it.** On folds 1-8, G-lite(wave
model)'s pooled NET on the ResNet is 0 [−26, 28] (`results/29_resnet_comparison.json`)
- it includes zero there already, unlike on Ribeiro (79 [41, 119]). Running
it on Chapman anyway is honest reporting, not a second chance dressed up as
a second main test: a null or negative ResNet+G-lite Chapman result is the
expected outcome stated in advance, not a new failure to explain away.

**Which version of G reaches Chapman, and why.** The wave model (WP5) that
this project already has produces only PR, QRS and a derivable heart rate -
not the V1/V6 amplitude measurements full G needs (`results/24_chapman_readiness.json`'s
coverage table). So only **G-lite** (PR, QRS, heart rate; full G cannot be
run on Chapman at all without a different measurement source for V1/V6).

Two different tests were run on folds 1-8 (`results/24_chapman_readiness.json`,
`results/25_same_tool_and_bias.json`), and they disagree, for a reason that
is itself the finding: **a cross-source swap** (fit G-lite on Uni-G, score
it with the wave model's values, same model and threshold) fails badly -
NET goes negative for all three diagnoses (1AVB −140, CRBBB −12, CLBBB −34).
**The same-tool test** (fit G-lite AND score it using *only* the wave
model's own measurements, same leave-one-fold-out as every other system)
gives pooled NET(G-lite-on-wave-model vs A0) = 79, 95% CI [41, 119],
entirely above zero - clearing `configs/chapman_decision_rule.yaml`'s
pre-registered pass mark. Its interval **overlaps** G-lite-on-Uni-G's own
pooled NET (56 [14, 99]) - the two are not shown to differ, only both shown
to be positive. Per diagnosis: 1AVB 27, 95% CI **[−3, 56] - this interval
includes zero**, the same hardest-diagnosis pattern seen everywhere else in
this project; CRBBB 19 [3, 35]; CLBBB 33 [15, 52].

**Per `configs/chapman_decision_rule.yaml`: the pass mark is met, so G-lite
is used on Chapman - UNCHANGED.** G-lite and its cut-offs are fit **only**
on PTB-XL folds 1-8, using the wave model's own measurements (the same-tool
fit above) - the same model, coefficients and decision threshold are then
applied to Chapman's wave-model measurements as they are. **No refitting,
no recalibration, no new cut-offs on Chapman** - it is scored once, frozen,
external-test-only (CLAUDE.md's standing rule), exactly like every other
system here. The lesson from the two folds-1-8 tests is not "the
measurement tool is unusable," it is "a model must be fit and scored with
the same measurement source" - ordinary, expected behavior for any
statistical model, logged in `PAPER_NOTES.md` as confirming the tool
matches, not as a new method.

Why the cross-source swap specifically fails is in `results/25_same_tool_and_bias.json`'s
bias/spread table: QRS has a large but *stable* wave-minus-UniG bias
(+26 to +38 ms across NORM/1AVB/CRBBB/CLBBB) - a roughly constant shift a
cross-source model tolerates reasonably well. PR does not: wave reads PR
**longer** than Uni-G in NORM (+18.8 ms) but **shorter** in 1AVB (−18.5 ms) -
a sign flip between the negative and positive class that a model calibrated
on Uni-G's scale cannot survive, which is why 1AVB's cross-source NET (−140)
is far worse than CRBBB's or CLBBB's. A second check
(`results/28_hr_disagreement_and_tool_bias.json`, report-only, the wave
model is not corrected or retrained) compared the wave model's PR/QRS
against 12SL and ECGDeli too. **Corrected conclusion: the wave model is
biased against both Uni-G and 12SL, not just against Uni-G alone, and
ECGDeli's disagreement does not explain that away.** Uni-G and 12SL agree
closely with each other on QRS (within 2 ms of each other), and the wave
model reads QRS wider than *both* of them, by a similar amount for each
(+26 ms vs Uni-G, +28 ms vs 12SL) - this is the wave model carrying a real,
consistent QRS bias against two independent tools that agree with each
other, not an artifact of Uni-G specifically. ECGDeli disagrees with the
wave model by yet more, in the same direction (−37 ms, i.e. ECGDeli's own
QRS reads wider still than the wave model's) - this is a *separate, third*
disagreement, not evidence that the wave model's own bias against Uni-G/
12SL is somehow an ECGDeli artifact; the two findings sit side by side, the
second does not cancel the first. PR shows the same pattern at smaller
scale: Uni-G and 12SL agree closely on PR (+12.4 ms, +11.8 ms wave-minus-
each, within 1 ms of each other), so the wave model's ~12 ms PR bias is
real and consistent against both. ECGDeli disagrees by roughly 100 ms,
most likely because ECGDeli's `PR_Int_Global` measures a different
quantity under the same column name (e.g. the PQ segment, not the full PR
interval) - its own separate problem, not a comment on the wave model.

**Extra-beat problem - reported as a limitation, not corrected.** A
proposed per-beat quality check (flag detections far smaller than a
record's own largest peak) was **not approved** - a genuine ectopic beat
can be taller than a normal QRS, and one tall beat could cause normal beats
to be wrongly flagged. The wave model is used as-is. Across all of folds
1-8, the wave model's heart rate differs from Uni-G's by more than 20% in
**1.92%** of records (335/17,414) overall; by diagnosis: NORM 0.76%, 1AVB
3.94%, CRBBB 4.17%, CLBBB 0.93%, AFIB 4.79%, SBRAD **7.47%** (the highest,
consistent with the beat-overcounting already found there), LNGQT 0.0%
(`results/28_hr_disagreement_and_tool_bias.json`).

**Label mapping, G-lite's three diagnoses to Chapman's own vocabulary -
verified against Chapman's own label file** (not signals, not any model
result): `ConditionNames_SNOMED-CT.csv` on the dataset's own PhysioNet page
(`physionet.org/content/ecg-arrhythmia/1.0.0/`), fetched and read in full.
1AVB maps exactly - Chapman's own acronym is literally `1AVB` ("1 degree
atrioventricular block", SNOMED 270492004). CRBBB maps to Chapman's `RBBB`
("right bundle branch block", SNOMED 59118001) - **not an exact match,
and Chapman has no complete/incomplete split for RBBB or LBBB at all**: this
single label may include incomplete RBBB cases our CRBBB does not. CLBBB
maps to Chapman's `LBBB` (SNOMED 164909002) - same caveat, and Chapman
additionally lists `LBBBB` ("left back bundle branch block") and `LFBBB`
("left front bundle branch block") at that *same* code, which look like
fascicular-block variants folded into the same SNOMED code, not true LBBB
subtypes - worth a second look before the Chapman run, not resolved here.
The earlier draft of this mapping listed alternate codes (713427006,
733534002) that do **not** appear in Chapman's own file at all - corrected
here after checking, per CLAUDE.md's "never invent results."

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

## Dress rehearsal (software test, not a result)

`scripts/31_final_test.py --mode rehearsal` runs the **exact** final-test
script end to end, with folds 1-6 as the fit folds and folds 7, 8 as a
pretend test (both inside the already-unlocked 1-8 range - no lock
touched). Output: `results/31_final_test_rehearsal.json`, never cited as a
finding. It checked:

- **Row counts**: 13,069 fit / 4,349 test records - matches folds 1-6 and
  7+8's known sizes exactly.
- **Patient overlap**: 0 patients shared between the fit and test sets
  (11,271 fit patients, 3,752 test patients) - the exact check the real
  freeze must also pass.
- **Labels**: positive counts per diagnosis in both fit and test are within
  the expected range for each fold's known prevalence (e.g. 1AVB: 474
  fit / 160 test).
- **Missing values**: Uni-G's per-column missing counts in both fit and
  test are tiny and consistent with the full-data numbers already reported
  (`results/02_measurement_source_missingness.json`) - nothing broke when
  the data was re-sliced into this fit/test split.
- **Cut-offs**: every system's frozen decision threshold (chosen once, by a
  nested search strictly inside the fit folds) came back inside (0, 1), in
  a plausible range (0.22-0.57) - no degenerate always-0/always-1 threshold.
- **Output tables**: the same pooled NET/AUPRC-diff table the real test
  will produce rendered correctly, with the expected-precision effect
  already visible (pooled G NET 31 [6, 54] on Ribeiro vs the full-data 150
  [103, 196]; 12 [−5, 28], crossing zero, on the ResNet) - this is the
  basis for the "Expected precision" section above, not a separate guess.

**This is a software test. None of its numbers are a result** - the fit/
test split (1-6 / 7,8) is not folds 9/10, and is never to be reported as
if it were.

## Freeze package

Everything needed to run the real final test once, and to show afterward
exactly what ran:

- **Commit**: this plan and `scripts/31_final_test.py` are committed
  together; the commit hash is in `git log` for this file at the time of
  this revision (not restated here as a literal string, since restating a
  hash inside the file it names would go stale the moment the file changes
  again - `git log --oneline -- final_test_plan.md` finds it).
- **Model checksums** (sha256, computed directly, not copied from any
  release page):
  - Ribeiro model (`data/raw/ribeiro_model_extracted/model/model.hdf5`,
    25,826,560 bytes): `93232c0dcecf2ac62cfa17758b86beb6bbf1fff36a4fb228f383b03af181a661`
  - ResNet final model (`checkpoints/resnet/final.pt`, 222,311,579 bytes):
    `11e4accc7c62a8a7d7a683205da317adeb2d8e30af5e35358e125b496feaa8ba`
- **Cut-offs**: **not fixed yet** - the real freeze (folds 1-8 combined)
  has not been run; only the rehearsal's folds-1-6 thresholds exist so far
  (`results/31_final_test_rehearsal.json`'s `thresholds` block). The real
  thresholds are produced by, and committed alongside, the real run itself
  (`results/31_final_test_real.json`), not chosen in advance of it.
- **Inputs**: G = `["logit(neural_prob)"] + [PR_Int_Global, QRS_Dur_Global,
  HR__Global, R_Amp_V1, S_Amp_V1, Rp_Amp_V1, R_Amp_V6, S_Amp_V6, Q_Amp_V6]`,
  each with its own `_missing` flag (19 features total, from Uni-G).
  G-lite(wave model) = `["logit(neural_prob)", PR_Int_Global, QRS_Dur_Global,
  HR__Global]` with their `_missing` flags (7 features), from
  `results/03_wave_model_predictions_folds1to8.csv`'s `pr_ms`/`qrs_ms`/
  `60000/rr_ms`. A0's input is `logit(neural_prob)` alone.
- **Package versions** (this machine, pinned, not re-resolved):
  torch 2.9.1+cu126, scikit-learn 1.7.1, pandas 2.3.1, numpy 2.3.1, scipy
  1.15.3, wfdb 5.18.0.
- **The one command**: `python scripts/31_final_test.py --mode real
  --i-have-go-ahead`.

  **Two prerequisites this command does not itself satisfy, flagged
  plainly rather than glossed over:**
  1. The Ribeiro prediction CSV it reads
     (`results/10_ribeiro_predictions_folds1to9.csv`) covers only folds
     1-9 - fold 10 has never been run through the (frozen, unretrained)
     Ribeiro model, because fold 10 has never been unlocked. Generating
     those predictions for the first time is itself part of "unlock folds
     9/10" (step 1 of the one-shot test above) - it needs a small, already
     party-written extension of `scripts/10_run_ribeiro_folds1to9.py` (pass
     `allow_fold10=True` and add fold 10 to its fold list), not a new
     design.
  2. The ResNet OOF predictions CSV
     (`results/23_resnet_oof_predictions_folds1to8.csv`) covers only folds
     1-8, by construction (it is out-of-fold on the CV splits, which never
     touch 9/10). Scoring the ResNet on folds 9+10 needs a **new inference
     script**, not yet written, that loads `checkpoints/resnet/final.pt`
     (with its saved `mean`/`std` normalization) and runs it on folds
     9+10's raw signals once. This script does not exist yet and must be
     written and reviewed before `--mode real` can include the ResNet.
  3. **H's frozen hyperparameters are a known open item**, not yet
     reconciled with the "Freezing procedure" table above: that table says
     H uses the modal hyperparameter combination from the 8 original
     per-fold grid searches, but those searches' `best_params_` were never
     saved to disk (only their predictions). `scripts/31_final_test.py`
     substitutes a fresh nested grid search strictly inside the fit folds
     as a stand-in, used in the rehearsal above - Parth should confirm
     this substitution before `--mode real` is run, or ask for the modal
     value to be recovered/recorded first.

## What this plan deliberately does not include

- No new rule or combiner design (C and E's "no third design" commitment,
  `PAPER_NOTES.md`, still holds - this plan tests existing designs, it does
  not propose new ones).
- No re-tuning of H's hyperparameters on folds 9/10 or Chapman.
- No changing the success/failure bar after seeing any result from folds
  9/10 or Chapman.

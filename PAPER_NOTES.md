# Paper notes — design decisions, with reasons and dates

Append-only log. Each entry: date, decision, reason.

## 2026-12-26

- **New paper, not a repair of the old draft.** Parth's decision. The old paper's
  Chapman-Shaoxing evaluation numbers have unrecoverable train/test provenance
  (0-byte split files — see `reports/00_lightv2_verification.md`) and its safety
  claim was already found by the original project to be unsupportable. Reusing any
  of its results would carry that contamination into a new claim.

- **Main classifier is a new 1D ResNet trained only on PTB-XL**, with out-of-fold
  predictions for folds 1-8 (Phase 3 of the build plan). Reason: it is the only
  classifier whose training data we can prove, by construction, excludes PTB-XL
  and Chapman. **Superseded below (same date) by the Ribeiro-pretrained-model
  decision.**

- **Main classifier changed to the pretrained Ribeiro et al. 2020 model**
  (`antonior92/automatic-ecg-diagnosis`, MIT licence), used as-is, not
  retrained. Parth's decision, overriding the ResNet-from-scratch plan above.
  Reason: its training data (2,322,513 Brazilian TNMG/CODE-study ECGs) is
  CONFIRMED by the peer-reviewed paper itself to exclude PTB-XL and Chapman —
  a stronger provenance guarantee than a from-scratch run would add, at zero
  training cost. See `reports/04_ribeiro_model_verification.md`. Reproduced
  its published Table 2 metrics on the authors' own 827-ECG CODE-test set
  before using it further (within ~0.02-0.03 F1 on every class; see
  `reports/05_ribeiro_reproduction.md`), per Parth's explicit gate. The
  `ResNet1d` architecture already built (`src/neural/resnet1d.py`) is kept for
  Phase 7's second, deliberately-weaker standard model trained on PTB-XL from
  scratch, per the build plan — not deleted, just no longer the main pilot
  classifier.

- **Signal-scale resolved empirically, not from the docs.** The Ribeiro
  model's README/Zenodo pages contradict themselves ("scale 1e-4V" vs
  "multiply V by 1000"). Tested both interpretations against the 827-ECG
  CODE-test set: feeding `ecg_tracings.hdf5` unchanged (×1) reproduces
  published Table 2; multiplying by 1000 collapses the model (near-zero
  specificity on every class). Verdict: the HDF5 file is already in the
  model's expected scale for the CODE-test file itself — feed it unscaled.

- **PTB-XL's own conversion factor is ×2.05 from mV, not ×1 and not ×10.**
  The docs' literal "1e-4V" claim (factor 10 from mV) is wrong, not only
  internally inconsistent: tested on all 17,418 folds-1-8 records, factor
  10 visibly degrades AUROC on every class (mean 0.957 vs 0.985), especially
  LBBB and SB. The ×2.05 factor was first derived from matching median
  per-lead peak-to-peak amplitude between PTB-XL (confirmed mV) and the
  CODE-test HDF5 (253 fully-unpadded records), then independently confirmed
  as the best-AUROC choice among 1.0, 2.05, 10.0 on real PTB-XL labels
  (1dAVb/RBBB/LBBB/SB/AF/ST vs 1AVB/CRBBB/CLBBB/SBRAD/AFIB/STACH). See
  `reports/06_unit_padding_and_scale.md`.

- **Padding rule for PTB-XL: 48 zero samples at the start, 48 at the end**
  (4000 resampled samples to 4096). Confirmed from the CODE-test HDF5 data
  itself (826 of 827 records pad symmetrically; the 4000-sample bucket is
  exactly 48/48), not only from the README's prose description.

- **Lead order correction:** the model's lead order is
  DI,DII,DIII,AVL,AVF,AVR,V1-V6, re-read directly from both READMEs.
  `reports/05_ribeiro_reproduction.md` briefly recorded this wrong
  (AVR,AVL,AVF swapped) before any PTB-XL conversion code was written;
  caught and fixed same-day, logged here for the record.

- **F1 gap vs published Table 2 explained, not hand-waved.** Compared our
  CODE-test predictions to the authors' own dnn.csv row by row
  (scripts/08_gap_check.py): agreement is 824-827 of 827 per class (over
  99.6%, exact for LBBB). For RBBB/LBBB our probabilities are perfectly
  separable by a shared threshold with dnn.csv (functionally identical
  model). For 1dAVb/SB/AF/ST, a small number of records (1-3 of 827 per
  class) are not reproducible by any single threshold, meaning our
  probabilities are not bit-identical to theirs there; because these
  classes have the fewest true positives, a single flip visibly moves F1.
  Root cause of those few differences: **unknown** (candidates: TF/Keras
  version difference from 2020, or the float64 upcast h5py does on read vs
  the docs' stated 32-bit float — neither confirmed). Reported as unknown
  rather than guessed at, per Parth's instruction.

- **LightV2 (old classifier) excluded from this project.** Reason: its training
  data provenance could not be CONFIRMED by any artifact (see Step 1 verification)
  — only asserted in code comments and docs. Parth's rule: documented claims alone
  do not pass. It will never be tested on Chapman either way (that corpus is
  reserved for the new ResNet's external test).

- **Three checked assets reused as-is, unedited:** the 35-node ontology
  (`ECGenius-Ontology-CDSS/ontology/labels.csv`), the 79 guideline chunks
  (`ECGenius-Ontology-CDSS/ecgenius_v2/rag/index/meta.json` and the markdown they
  come from), and the wave (P/QRS/T) model
  (`ecgenius-specialist-experts/ecgenius-wp5`). Copies live in `kb/`.

- **`ontology/rules.csv` and `rules_v2.csv` are reference only, not validated.**
  No cardiologist has reviewed them. They may inform what cut-offs to compare
  learned rules against in Phase 4, but no claim of clinical approval is made
  anywhere in this project until Parth confirms a reviewer.

- **Main measurement source is Uni-G, not 12SL.** Reason (build plan task 2.6,
  decided on folds 1-8 only, before fold 9 was ever read): 12SL is missing
  `PR_Int_Global` on 9.27% of folds-1-8 records (1,615/17,418) — almost
  certainly rhythms where 12SL declines to report a PR interval (e.g. AFIB,
  where PR is not clinically valid) — while Uni-G's worst column misses only
  0.37% (`RR_Mean_Global`) and most columns miss 0.02% (4 records entirely
  absent from Uni-G's output). See `results/02_measurement_source_missingness.json`.
  12SL and ECGDeli are kept for the later robustness check (build plan task
  7.3), not discarded.

- Headroom check shows real signal but a flat measurement cutoff would do
  more harm than good on its own. On folds 1-8, at each class's own
  best-F1 model threshold: for 1AVB, 102/234 missed cases have PR>=200ms,
  but so do 1,181/16,395 correct negatives (about 11.6 false alarms per
  recovered case). CRBBB: 12 recoverable vs 1,335 new FPs (about 111:1).
  CLBBB: 40/44 missed cases cross QRS>=120ms (91%, the strongest signal of
  the three) but still 1,410 correct negatives also cross it (about 35:1).
  Reported plainly per the project's "report bad results too" rule. This is
  the concrete argument for Phase 4 needing a real combiner, not a flat
  cutoff rule layered on top of the model. See
  reports/07_ptbxl_folds1to9_results.md.

- PTB-XL folds 1-9 run complete, fold 9 saved unscored. The Ribeiro model
  (unretrained) ran on all 19,601 folds-1-9 records with 0 errors. AUROC
  0.964/0.996/0.998 for 1dAVb/RBBB/LBBB on folds 1-8 (AUPRC/F1 lower, as
  expected at 2.5-3.6% prevalence: 0.533/0.562, 0.811/0.819, 0.924/0.874).
  Fold 9's 2,183 predictions are saved in
  results/10_ribeiro_predictions_folds1to9.csv but not scored anywhere -
  reserved for the Phase 5 pilot. Fold 10 never requested.

- Lead order re-proven directly from the signals (Einthoven/Goldberger
  identities), not from any README text, since the authors' own pages
  describe the order inconsistently in different places. Confirmed on both
  the HDF5 and converted PTB-XL: channel 3=AVL, 4=AVF, 5=AVR - the existing
  code was already correct, nothing changed. See reports/08_rerun_checks.md.

- The 2.05 scale factor is an empirically fitted multiplier, not a claimed
  physical unit - reframed this way after a finer sweep (1.0/1.5/2.05/3.0/
  5.0) showed 1.5 scores marginally higher on both mean AUROC and mean
  AUPRC. Kept at 2.05 anyway, since it was derived independently via
  amplitude-matching before any PTB-XL label was consulted; switching to
  whichever factor scores highest against the same labels being evaluated
  would be tuning to win. The gap between 1.5 and 2.05 is small compared to
  how both beat the extremes (1.0, 3.0, 5.0), so no conclusion changes.

- G1 (neural score + PR/QRS/HR) genuinely helps for 1AVB and CRBBB in a
  patient-safe leave-one-fold-out comparison against the neural score
  alone: fixed clearly outnumbers broken with non-overlapping 95% bootstrap
  CIs (1AVB: 129 [107,151] fixed vs 60 [45,77] broken; CRBBB: 35 [24,47] vs
  11 [5,18] broken). For CLBBB the same comparison is weaker and not
  distinguishable from noise (CIs overlap). **This paragraph's original G2/H
  conclusion (below) was WRONG due to two bugs - see the corrected entry
  further down, same date.** ~~Adding V1/V6 wave-shape amplitude features
  (G2) added exactly zero value beyond G1 in all three diagnoses - reported
  as a plain negative result. Gradient boosting on the same inputs (H)
  underperformed plain logistic regression everywhere, and was net HARMFUL
  (broken > fixed) for both 1AVB and CRBBB - a more complex combiner is not
  automatically better here.~~ See reports/08_rerun_checks.md (original,
  now partly superseded) and reports/09_part_a_checks.md (correction).

- 1AVB's PR>200ms clinical cutoff disagrees heavily with PTB-XL's own SCP
  label: 75.2% of records with measured PR>200ms are NOT labeled 1AVB, and
  28.9% of labeled-1AVB records have PR<=200ms. Not a missingness issue (0
  missing). Root cause not fully determined, but AFIB explains 31.0% of the
  discrepant records (see below) - the remaining 69% is still open.

- **G2 bug found and fixed, H properly tuned - both changed the earlier
  conclusion.** `core_measurements()` only returns the 7 `*_Global` columns,
  so G2's V1/V6 features were silently all-NaN/constant, making G2 identical
  to G1; fixed by loading the full Uni-G file instead. H (gradient boosting)
  was previously run with one fixed, untuned config; now tuned by a small
  grid search strictly inside each outer fold's training part. Corrected
  result: G2 (V1/V6 wave-shape) now shows a real, significant gain for LBBB
  specifically (NET 27 [11,44], where G1 alone was not distinguishable from
  noise, NET 7 [-6,21]) - matching the clinical intuition that LBBB is a
  morphology diagnosis, not just a duration one. Tuned H is now competitive
  with or better than G1/G2 on every diagnosis, the opposite of the earlier
  (buggy) finding that it was harmful. See reports/09_part_a_checks.md.

- ECGDeli's PR_Int_Global barely agrees with 12SL or Uni-G (MAE over
  100ms, agreement on the clinical ">200ms" call around 10%, worse than
  chance), while 12SL and Uni-G agree closely (9ms MAE, 96% agreement).
  This independently supports the earlier choice of Uni-G as the main
  measurement source via a different line of evidence (cross-source
  consistency, not missingness) and flags ECGDeli's PR column as a likely
  definitional or measurement problem, not previously known - not
  investigated further since ECGDeli was already secondary. Of the 1,364
  records with PR>200ms but no 1AVB label, 423 (31.0%) are AFIB (no true P
  wave, so an automated "PR interval" there isn't measuring AV conduction)
  - a real but partial explanation of the label/measurement disagreement.

- **2026-12-26: Gate committed (`configs/gate.yaml`) before any learned
  rule is scored.** Fold 9 is now locked in code (`src/data/folds.py`,
  `Fold9LockedError`), same mechanism as fold 10, because fold 9 alone has
  too few positive cases per diagnosis (80 1AVB, 55 CRBBB, 54 CLBBB out of
  about 2,183 records) to trust as a one-shot pilot test by itself. Folds 9
  and 10 together become the frozen final test, scored once, each fold
  also reported separately. Go/no-go for Phase 4's learned rules uses
  cross-validation on folds 1-8 only, with the pass mark: NET interval
  above zero, at least 2 fixed per 1 broken, and macro F1 beating 95 of 100
  shuffled runs. Recorded explicitly: G1/G2/H's results on folds 1-8 were
  already known before this gate was written - the gate governs the
  learned-rules comparison (C) only, and is never to be presented as if it
  were set blind.

- **2026-12-26: Phase 4 out-of-fold scheme kept as leave-one-fold-out, not
  the PDF's literal 4 fold-pairs.** The build plan's Phase 3.2 wording (hold
  out {1,2}/{3,4}/{5,6}/{7,8} in turn) was written for retraining a neural
  network per fold-pair. This project never retrains a neural network - the
  Ribeiro model is fixed and pretrained, never trained on PTB-XL - so that
  rationale doesn't apply. What's actually learned out-of-fold in Phase 4
  (the small trees, the 2-feature combiner) reuses the same 8-individual-
  fold leave-one-out scheme as G1/G2/H (`reports/09`), for a fair comparison
  against those already-reported numbers rather than introducing a second,
  coarser CV grouping partway through.

- **2026-12-26: Phase 4 gate result is PARTIAL, not GO.** Small decision
  trees (depth 1 for 1AVB, depth <=3 for CRBBB/CLBBB) learned out-of-fold on
  folds 1-8, turned into add-one-smoothed leaf evidence (missing measurement
  -> 0), combined with the neural score via a 2-feature logistic regression
  (system C, per the build plan's exact formula). Applying the pre-committed
  gate (`configs/gate.yaml`) to C: **CRBBB passes** all three criteria (NET
  [5,36], ratio 2.17). **1AVB fails** both the NET-above-zero and the ratio
  criterion (NET [-34, 0.02], ratio 0.68). **CLBBB's NET is positive** ([2,
  36]) **but its ratio (1.80) falls short of the required 2.0.** The macro-F1-
  beats-shuffled criterion passes (100/100). Per the build plan's own
  decision table, meeting the pass mark for one of three diagnoses is the
  PARTIAL outcome ("the paper becomes 'where measured evidence helps.' Parth
  decides"), not GO or STOP. Reported without softening in
  `reports/10_phase4_rules.md`.

- **2026-12-26: G (plain logistic regression on the neural score plus raw
  measurements, already built for `reports/09`) beats C on every one of the
  three diagnoses** (NET 76 vs 21 for 1AVB, 41 vs 21 for CRBBB, 27 vs 20 for
  CLBBB), and matches or beats H in most cases too. The build plan says
  outright: "If G or H matches or beats C: the rules add explanation, not
  extra accuracy. The paper must say so." Recording that this is exactly
  what happened here, plainly, per that instruction - not treated as a
  reason to adjust C's design to try to win, which would violate "do not
  tune to win."

- **2026-12-26: PARTIAL accepted by Parth. One redesign approved, committed
  before running (`configs/gate_v2.yaml`), and no second redesign will
  follow it if this also fails.** Chosen specifically *after* seeing C fail
  the gate and G beat C on every diagnosis - recorded here so this is never
  later presented as if it were chosen blind. New system E,
  "ontology-guided graded evidence": logistic regression on the neural score
  plus only the continuous measurements `kb/ontology/labels.csv` actually
  links to that diagnosis in its own description text (1AVB: PR interval
  only; CRBBB: QRS duration + V1 R/S/R' amplitude + V6 S amplitude; CLBBB:
  QRS duration + V1 R amplitude + V6 R amplitude) - not re-derived from
  whatever scored best in Phase 4. Each measurement's contribution is
  reported in log-odds against a fixed reference value (the median of that
  measurement among non-missing, disease-negative folds-1-8 records,
  computed once). A missing measurement's own term is forced to exactly
  zero (multiplied by (1-missing_flag), not merely given a small learned
  coefficient); a separate missing-flag term is still in the model and
  reported separately, since the fact of missingness can itself carry
  information distinct from the measurement's value. Compared against A0,
  C (kept in every table), G (all measurements, no ontology filter),
  E-wrong (rotated to a different diagnosis's linked measurements), and
  E-shuffled (100 label-shuffled refits). Pass marks (per diagnosis and
  pooled, full detail in `configs/gate_v2.yaml`): E vs A0 uses the same
  three criteria as the original gate; E vs G requires AUPRC not worse by
  more than 0.01 (lower bound of the difference's 95% interval); E vs
  E-wrong is reported with its interval, no threshold set. Folds 9 and 10
  remain locked throughout - this redesign only touches folds 1-8.

- **2026-12-26: System E result - neither pass mark cleared, as committed in
  `configs/gate_v2.yaml`.** E vs A0: CRBBB and CLBBB both now pass
  (net-above-zero and ratio≥2 - an improvement over C, which only passed for
  CRBBB), but 1AVB still fails outright (ratio 1.00) and the pooled ratio
  (1.72) falls short of 2.0, so "every diagnosis and pooled" is not met. E
  vs G: E loses on AUPRC for all three diagnoses once the bootstrap interval
  is checked against the pre-committed 0.01 slack, not just the point
  estimate (1AVB clearly, −0.046; CRBBB and CLBBB narrowly, lower CI bound
  just past −0.01 in both cases). E vs E-wrong: only for CLBBB is the
  correct ontology link significantly better than a deliberately wrong one
  (interval fully above zero); for 1AVB and CRBBB the interval crosses zero.
  Per the pre-commitment, **no third design follows this one.** Full numbers
  and the raw fixed/broken sign-check Parth asked for: `reports/11_system_e.md`.
  Honest bottom line carried forward: across C (trees) and E (ontology-
  filtered linear model), neither beats G (a plain logistic regression on
  all raw measurements, no ontology filter) on accuracy in this pilot - the
  case for either design, if there is one, remains explanatory
  (`rules/rules.md`, E's per-measurement log-odds-vs-reference numbers), not
  accuracy.

## 2026-12-27

- **PARTIAL (system C) accepted, system E's result also accepted, no third
  rule/ontology design will be tried. The paper's framing changes:** it is
  now a comparison of ways to add ECG measurements to a neural classifier,
  not a single proposed method - Parth's decision, recorded verbatim because
  it changes what the paper claims to contribute. C and E stay in every
  results table as tested methods that did not beat G, not removed for
  looking worse.

- **Every design tried on folds 1-8, with its outcome, in one place** (the
  numbered reports have the full numbers; this is the index):

  | Design | What it is | Verdict |
  |---|---|---|
  | A0 | LR on the neural score alone | Baseline every comparison is measured against |
  | B | Phase 4 tree's evidence alone, no neural | Fails badly - much worse than A0 everywhere (pooled NET −786, `reports/10`) |
  | **C** | Small tree evidence + neural, 2-feature LR ("the rules") | **PARTIAL then downgraded**: passed the folds-1-8 gate for CRBBB only (`reports/10`); its pooled NET interval, computed correctly with a joint bootstrap, crosses zero (`reports/12`) - weaker than first reported |
  | D | C refit on shuffled labels (null control) | Behaves like noise, as a null should (`reports/10`) |
  | Phase-4 "E" (wrong-rule control, not to be confused with system E below) | C applied to a *different* diagnosis's rule | Near-A0/noise for CRBBB/CLBBB, consistent with C not just adding arbitrary noise (`reports/10`) |
  | F | Neural + fixed published cut-off (no learning) | Small, inconsistent effect, close to neutral (`reports/10`) |
  | **System E** (ontology-guided graded evidence - the one approved redesign) | LR on neural + only the measurements `kb/ontology/labels.csv` links to that diagnosis, each shown as log-odds vs a fixed reference | **Improved on C but still failed**: 2/3 diagnoses now pass vs A0 (CRBBB, CLBBB), 1AVB still fails, pooled ratio 1.72<2.0; loses to G on AUPRC for all three diagnoses at the pre-committed 0.01 slack (`reports/11`) |
  | E-wrong | System E with a rotated (wrong) ontology link | Only for CLBBB is E significantly better than this; not for 1AVB/CRBBB (`reports/11`) |
  | E-shuffled (100 repeats) | System E refit on shuffled labels | Beats null 100/100 - the direction is real even where the magnitude isn't enough (`reports/11`) |
  | **G** | LR on neural + all 9 raw measurements (PR/QRS/HR/V1/V6 shape), no ontology/tree filter | **Best design tried** - highest or tied-highest F1/AUPRC/NET on every diagnosis and pooled (`reports/12`); not beaten by anything else tested |
  | H | Gradient boosting, same inputs as G, tuned inside each training fold | Competitive with G - best raw AUPRC on CRBBB/CLBBB, but its own NET interval is shakier (crosses zero for CRBBB, `reports/12`) |

  **Even G, the winner, does not clear a pooled 2-to-1 fixed:broken ratio**
  (1.81) - its NET interval is clearly positive everywhere, but "clearly
  helps on net" and "helps at least 2-to-1" are different bars, and no
  design tested clears both, pooled, at once. 1AVB is the hardest diagnosis
  for every design without exception.

- **Wave-model-vs-Uni-G report finished by diagnosis** - all seven tracked
  diagnoses now reported (added SBRAD, LNGQT to the existing NORM/1AVB/
  CLBBB/CRBBB/AFIB rows), not just the three pilot diagnoses
  (`reports/03_wave_model_vs_ptbxlplus.md`). SBRAD shows the single largest
  RR disagreement in the table (47.4ms MAE, larger than AFIB's), a genuine
  and only partly-understood finding, not investigated further - flagged as
  a risk for Phase 7's SBRAD rule design the same way CLBBB/CRBBB's QRS
  bias was flagged for Phase 4.

- **Second classifier proposed, not trained** - a standard 1D ResNet
  (`src/neural/resnet1d.py`, already built, unchanged) on raw PTB-XL signal,
  3 output heads (1AVB/CRBBB/CLBBB only, to stay directly comparable to the
  Ribeiro-model results), standard AdamW/ReduceLROnPlateau/pos_weight
  settings, batch size 64 (confirmed to fit this machine's 6GB GPU with
  room to spare - benchmarked directly, not estimated). **Design decision:**
  uses the build plan's original 4-fold-pair out-of-fold scheme (hold out
  {1,2}/{3,4}/{5,6}/{7,8} in turn), not Phase 4's 8-fold leave-one-out -
  because this is the one place in the project where a neural network is
  actually retrained per split, which is exactly what that scheme was
  written for. Expected GPU time ~3.5-4.5 hours on this machine, measured
  from a real benchmark run, not a spec-sheet guess. **Waiting for Parth's
  OK before training anything** (`reports/13_resnet_proposal.md`).

- **`final_test_plan.md` drafted, not run.** Main comparison is G vs A0; H/C/E
  are secondary and not given a second pass/fail chance (they already failed
  their own folds-1-8 gates). Folds 9+10 scored together once, each fold
  also reported separately; every system is refit one final time on all of
  folds 1-8 first (never per-outer-fold) with hyperparameters fixed in
  advance - no threshold or weight is touched after folds 9/10 are unlocked.
  Success/failure stated in advance: a diagnosis is confirmed if NET is
  clearly positive, ratio≥2, and AUPRC-diff is clearly positive, all three;
  overall success needs ≥2 of 3 confirmed and not just 1AVB alone (the
  diagnosis already known weakest everywhere). Chapman-Shaoxing follows,
  frozen, external-test-only, after folds 9+10 - CLAUDE.md's standing rule,
  unchanged.

- The two "knowledge graphs" in the old repo are kept separate, not merged.
  `ontology/labels.csv` (35 nodes: 1 root + 5 categories + 22 diagnoses + 7
  patterns) is canonical for *labels*. `ecgenius_v2/knowledge_base/relationships/`
  (`nodes.yaml`/`edges.yaml`, Disease/Finding/Symptom/... types) is the source for
  *relationships* (SUGGESTS/DIFFERENTIATES_FROM/etc). Both copied into `kb/` as
  separate files.

- **2026-12-27: ResNet training approved by Parth, settings fixed in
  `configs/resnet.yaml` before the first training run.** Two points the
  proposal left open are now pinned down. (1) Validation for the learning-rate
  schedule and early stopping is one of the six training folds, never the
  held-out pair, so each CV network trains on 5 folds, not 6. (2) The final
  folds-1-8 model has no validation part, so its epoch count and learning
  rates come from the 4 CV runs by a written rule (median best epoch; lower
  median learning rate per epoch). No setting will be changed to raise a score.

- **2026-12-27: training script rewritten once, before any real training run,
  for reliability - not for a higher score.** A first attempt
  (`scripts/22_train_resnet.py`, never committed) used per-record WFDB reads
  through a `DataLoader` with worker processes; on this machine that hit a
  Windows shared-memory/page-file limit (error 1455) under multiprocessing
  and was slow even after working around it (~125-150s/epoch). It was
  replaced by `scripts/22_build_signal_cache.py` (one int16 array of all
  folds-1-8 signals, built once) and `scripts/23_train_resnet.py` (the whole
  array held on the GPU, no multiprocessing, no `DataLoader` at all - ~55-60s/
  epoch). Same architecture, same `configs/resnet.yaml` settings, same CV
  splits; only how signals reach the GPU changed. The abandoned script and its
  partial checkpoints were deleted (never committed, no result had been
  reported from them).

- **2026-12-27: Chapman readiness checked on folds 1-8, G-lite's gain does
  NOT survive a measurement-source swap at a fixed operating point.**
  `scripts/24_chapman_readiness.py` / `results/24_chapman_readiness.json`.
  The wave model (WP5) produces only PR, QRS and a derivable heart rate of
  G's 9 inputs - not the V1/V6 amplitudes - so only G-lite (those 3) can be
  tested this way. G-lite was fit on Uni-G values, then its already-fitted
  per-fold models/thresholds were applied unchanged to the wave model's
  version of the same 3 quantities, on the same held-out rows. NET goes
  negative for all three diagnoses (1AVB −140, CRBBB −12, CLBBB −34) - worse
  than A0, not just a smaller gain - even though AUPRC ranking partially
  survives (CRBBB +0.052, CLBBB +0.021, 1AVB −0.020 vs A0). Conclusion: a
  model fit on one measurement source cannot be pointed at a different
  source's values without refitting and re-thresholding on that source - the
  ranking signal partly transfers, the calibrated decision does not. Chapman
  readiness is therefore **not confirmed**; `final_test_plan.md`'s Chapman
  section states G-lite must be refit on whatever tool is actually used
  there, not carried over from Uni-G.

- **2026-12-27: SBRAD's 47ms RR disagreement (`reports/03`) is not simple
  beat-miscounting (2x/0.5x), it is driven by a small subset of records
  where the wave model counts implausibly many beats.** Same script/file as
  above. Only 4/509 SBRAD records (0.8%) show a wave-model/Uni-G RR ratio
  near 2.0 or 0.5 - the octave-error hypothesis is mostly ruled out, and the
  median ratio is 0.999 (near-perfect agreement for most records). But mean
  absolute RR difference rises sharply with the wave model's own `n_beats`:
  ~11-19ms for 7-8 beats (the expected range for a bradycardic 10s strip) vs
  245-1136ms for the 35 records (6.9%) where the wave model counted 11-19
  beats - implausible for a slow rhythm, pointing to spurious/extra beat
  detections (noise or a misidentified T-wave) in that subset, consistent
  with the wave model's overall RR bias in SBRAD (−35ms, i.e. it over-counts
  rate on average). Not fixed - flagged as a measurement-method risk to
  carry into Chapman, where the wave model (or whatever tool replaces it)
  would need the same check on bradycardic records before being trusted.

- **2026-12-27: why H beat G1/G2 in `reports/09` but G beats H everywhere in
  `reports/12`.** In `reports/09`, a loader bug made G2's V1/V6 columns
  silently all-missing, so G2's real inputs were the same 3 columns as G1
  (PR/QRS/HR) - against that weak a baseline, H's gradient boosting found
  real extra signal. Once the bug was fixed and G received its true 9 raw
  inputs (`reports/12_unified_table.md`), G's linear fit already captures
  most of the usable signal in that richer feature set, and H's added
  flexibility - tuned by nested grid search on this same ~13-17k-row,
  imbalanced, 8-outer-fold data - adds instability rather than signal, so G
  matches or beats H on every diagnosis and pooled.

- **2026-12-27: same-tool G-lite test (fit AND scored with the wave model's
  own measurements) passes the pre-registered Chapman decision rule -
  this reframes, not reverses, the earlier readiness finding.**
  `scripts/25_same_tool_and_bias.py` / `results/25_same_tool_and_bias.json`.
  Matching the measuring tool, not a new method: G-lite (PR, QRS, heart
  rate) was already defined in `results/24_chapman_readiness.json`; this
  just fits and scores it with one consistent source instead of mixing two.
  Pooled NET(G-lite-on-wave-model vs A0) = 79, 95% CI **[41, 119]**, clearing
  `configs/chapman_decision_rule.yaml`'s pre-registered pass mark (entirely
  above zero) - better than G-lite-on-Uni-G's own pooled NET (56 [14, 99]).
  Per diagnosis: 1AVB 27 [−3, 56] (crosses zero, same hardest-diagnosis
  pattern as everywhere else), CRBBB 19 [3, 35], CLBBB 33 [15, 52]. The
  earlier cross-source swap (fit on Uni-G, scored with the wave model) still
  fails badly (pooled NET −186 [−238, −131]) and is **kept in the paper**
  exactly as instructed - it is evidence that a model must be fit and scored
  on the same measurement source, not evidence that the source itself is
  unusable. Per the decision rule, **G-lite is used on Chapman**, refit on
  whatever measurement tool Chapman actually uses there - never the
  Uni-G-fitted coefficients.

- **2026-12-27: why the cross-source swap fails - PR's bias flips sign
  between NORM and 1AVB; QRS's bias is large but stable.** Same script.
  Wave-model-minus-Uni-G, folds 1-8: QRS bias is +26 to +38 ms across every
  group (NORM, 1AVB, CRBBB, CLBBB) - a roughly constant shift. PR is not
  stable: +18.8 ms in NORM but **−18.5 ms in 1AVB** - the wave model reads
  PR *longer* than Uni-G in the negative class and *shorter* in the positive
  class, a sign flip no model calibrated on Uni-G's scale can survive. This
  is the specific mechanism behind 1AVB's much worse cross-source NET (−140)
  compared to CRBBB's (−12) or CLBBB's (−34), whose bias is QRS-driven and
  stable.

- **2026-12-27: SBRAD's over-counted beats are mostly the wave model
  flagging a T-wave as a second QRS, confirmed by direct inspection, not
  just inferred from RR statistics - but not in every case.**
  `scripts/26_pick_overcounted_sbrad.py`, `scripts/27a_delineate_overcounted.py`,
  `scripts/27b_plot_overcounted.py`, `results/27_overcounted_plots/`. A
  "beat" in the wave model (`ecgenius-wp5`) is one QRS segment the ResUNet
  classifies in lead II, after only a 200ms-refractory-period cleanup - no
  other plausibility check exists. Re-running the model on 10 of the 35
  over-counted SBRAD records and plotting lead II with every detected QRS
  peak marked: most (e.g. ecg_id 10300, 15477) show a clear, regular pattern
  of true QRS - low-amplitude secondary detection - true QRS - low-amplitude
  secondary detection, the secondary one sitting where the T-wave (or
  possibly a prominent U-wave) falls, roughly doubling the count. One of the
  ten (ecg_id 21541) looks different: evenly spaced, similar-amplitude
  detections at a non-bradycardic rate (~72 bpm) with no clear true/false
  split - more consistent with a label/rate mismatch (PTB-XL's SBRAD call
  may be low-likelihood or borderline for that record) than a wave-model
  detection error.
  Quantitatively, a per-record "amplitude < 40% of that record's own largest
  detected peak" check flags the right beats in every visually-checked
  example, including the worst case (10300: 11 of 17 detections flagged,
  matching the visual count of spurious T-wave detections exactly) - a
  simpler "RR interval < 60% of the record's own median RR" check also
  works but misses records where the false detections alternate regularly
  with true ones (e.g. 15477), since alternation keeps both RR values near
  the median. Proposed to Parth, not yet applied to any result
  (`final_test_plan.md`/chat record has the exact proposal and its measured
  catch rate on these 10 examples).

- **2026-12-27: that quality check was not approved - the wave model stays
  unchanged, the extra-beat problem is reported as a limitation.** Reason
  given: a genuine ectopic beat can be taller than a normal QRS, and the
  proposed amplitude check could flag normal beats as unreliable in that
  case. Instead, counted how often the wave model's heart rate differs
  from Uni-G's by more than 20%, all of folds 1-8, by diagnosis
  (`scripts/28_hr_disagreement_and_tool_bias.py`,
  `results/28_hr_disagreement_and_tool_bias.json`): 1.92% of records
  overall (335/17,414); by diagnosis, NORM 0.76%, 1AVB 3.94%, CRBBB 4.17%,
  CLBBB 0.93%, AFIB 4.79%, SBRAD **7.47%** (highest, consistent with the
  over-counting already found there), LNGQT 0.0%.

- **2026-12-27: wave-model PR/QRS bias checked against 12SL and ECGDeli
  too, report only, model not touched.** Same script. QRS bias is close in
  direction and size against Uni-G (+26 ms) and 12SL (+28 ms) - these two
  agree with each other - but reversed against ECGDeli (−37 ms), pointing
  at ECGDeli measuring QRS longer than the other two tools agree on, not at
  the wave model being uniquely biased. PR is starker: Uni-G and 12SL agree
  closely (+12.4 ms, +11.8 ms) while ECGDeli disagrees by about 100 ms -
  most likely ECGDeli's `PR_Int_Global` measures a different quantity under
  the same column name (e.g. the PQ segment, not the full PR interval)
  rather than a real disagreement. Not corrected or retrained - report only,
  as instructed.

- **2026-12-27: corrected wording, three places.** (1) The 2026-12-27
  Chapman-readiness entry above says G-lite "must be refit on whatever tool
  is actually used" on Chapman - **superseded**: Chapman uses the same wave
  model already validated here, so G-lite is applied to Chapman UNCHANGED
  (fit once on PTB-XL folds 1-8 using the wave model's own measurements),
  not refit there - `configs/chapman_decision_rule.yaml` and
  `final_test_plan.md` corrected to say this. (2) Do not describe the
  same-tool test as G-lite "beating" G-lite-on-Uni-G - their pooled NET
  intervals (79 [41, 119] vs 56 [14, 99]) overlap; only state that both are
  above zero. (3) The same-tool test's 1AVB NET interval, [−3, 56],
  **includes zero** - stated as such, not glossed over.

- **2026-12-27: ResNet trained, folds 1-8, validation confirmed to come
  only from the training folds.** `configs/resnet.yaml`,
  `scripts/22_build_signal_cache.py`, `scripts/23_train_resnet.py` (already
  committed, `225c44d`). 4 CV splits, each holding out a distinct fold pair
  and validating on a different single fold drawn from the remaining six
  (`{held_out:[1,2],validation:3}`, `{[3,4],5}`, `{[5,6],7}`, `{[7,8],1}`).
  The training script computes train/validation/held-out as disjoint index
  sets per split (`tr` excludes both the held-out pair and the validation
  fold) and asserts no patient id appears in more than one of the three -
  this assertion held for all 4 splits (no exception raised; the run
  completed to "ALL DONE" in `results/23_cv_run.log`). Validation data
  therefore came only from the six training folds, never the held-out
  pair, and never fold 9 or 10. Final model trained on all of folds 1-8 for
  24 epochs (median of the 4 CV runs' best epochs: [23, 24, 32, 22]), with
  a per-epoch learning-rate schedule taken as the median-low of the 4 runs'
  own rate at each epoch - both rules fixed in `configs/resnet.yaml` before
  training, not chosen after seeing results. Output:
  `results/23_resnet_oof_predictions_folds1to8.csv`,
  `results/23_resnet_training.json`.

- **2026-12-27: A0/C/E/G/H/G-lite(wave model) run on the ResNet's
  out-of-fold predictions, folds 1-8 - the correction effect replicates on
  G, does not replicate on G-lite(wave model).**
  `scripts/29_resnet_comparison.py` / `results/29_resnet_comparison.json`.
  Same construction as `scripts/21_unified_table.py` and
  `scripts/25_same_tool_and_bias.py`, with the neural score swapped for the
  ResNet's own. Bare-classifier AUROC/AUPRC/F1, ResNet vs Ribeiro
  (`reports/07`'s numbers), folds 1-8: 1AVB AUROC 0.961 vs 0.964, AUPRC
  0.514 vs 0.532, F1 0.570 vs 0.562; CRBBB AUROC 0.992 vs 0.996, AUPRC 0.863
  vs 0.811, F1 0.839 vs 0.819; CLBBB AUROC 0.998 vs 0.998, AUPRC 0.925 vs
  0.924, F1 0.888 vs 0.874 - the two classifiers are close throughout,
  neither uniformly ahead.
  Pooled NET against the ResNet's own A0: **G = 53 [21, 85]** - entirely
  above zero, same direction as on Ribeiro (150 [103, 196] on folds 1-8
  there) - the measurement correction survives a second, independently-
  trained classifier. C = 56 [18, 95], E = 45 [14, 74], H = 40 [7, 75] - all
  above zero too. **G-lite(wave model), same-tool, on the ResNet = 0
  [−26, 28] - includes zero**, unlike on Ribeiro's folds 1-8 (79 [41, 119]).
  Reported plainly, not worked around: per diagnosis on the ResNet, 1AVB
  −13 [−30, 4], CRBBB 12 [−1, 25], CLBBB 1 [−13, 16] - all three include
  zero. G-lite's correction effect is not confirmed to be real on the
  ResNet specifically, even though it is on Ribeiro.

- **2026-12-27: corrected the wave-model-bias conclusion - the
  "2026-12-27: wave-model PR/QRS bias checked against 12SL and ECGDeli
  too" entry above (same date, further up) is WRONG in its conclusion,
  not in its numbers.** Parth's correction: Uni-G and 12SL agree closely
  with each other on QRS (within 2 ms: wave-minus-Uni-G +26.33 ms,
  wave-minus-12SL +28.37 ms), and the wave model reads QRS wider than
  *both* of them by a similar amount. That is the wave model carrying a
  real, consistent bias against two independent tools that agree with
  each other - not an artifact of picking Uni-G specifically. ECGDeli
  disagrees with the wave model by yet more, in the same direction
  (wave-minus-ECGDeli −36.77 ms, i.e. ECGDeli reads QRS even wider than
  the wave model does) - a *separate, additional* disagreement. It does
  not mean "ECGDeli is the outlier, not the wave model" - that was the
  wrong conclusion. Both are true at once: the wave model is biased
  against Uni-G/12SL, and ECGDeli disagrees with everyone by more still.
  PR shows the same pattern at smaller scale: Uni-G/12SL agree closely
  with each other (+12.36 ms, +11.79 ms wave-minus-each), so the wave
  model's ~12 ms PR bias against both is real too; ECGDeli's ~104 ms PR
  disagreement is still most likely its own separate definitional issue
  (e.g. the PQ segment under the same column name), not something that
  excuses the wave model's own, smaller, real bias. `final_test_plan.md`
  and `PROGRESS.md` corrected to say this plainly; the earlier entry is
  not deleted, only marked superseded in its conclusion here, per this
  file's append-only convention.

- **2026-12-27: direct comparisons, G against C, E and H, folds 1-8, both
  classifiers - "simple is best" only holds where the interval actually
  supports it.** `scripts/30_direct_comparisons.py` /
  `results/30_direct_comparisons.json`. Same fitted systems as every other
  table, only the reference point moves from A0 to C/E/H. On Ribeiro: G
  clearly beats C (NET 125 [83, 169], AUPRC diff +0.031 [0.013, 0.049]) and
  clearly beats E (NET 97 [57, 137], AUPRC diff +0.020 [0.009, 0.031]) -
  both intervals entirely above zero. G vs H is **not** distinguishable
  from zero on Ribeiro (NET 30 [−5, 66], AUPRC diff −0.005 [−0.018, 0.008])
  - the two are statistically tied, so "G beats H" is not supported, only
  "G is not worse than H, and is simpler." On the ResNet, none of G vs C/E/H
  clears zero on NET (−3 [−40, 34], 8 [−20, 35], 13 [−20, 43]); only G vs
  E's AUPRC difference does, narrowly (+0.008 [0.002, 0.014]). Conclusion
  stated at the strength the data actually supports: G is the simplest
  design that is clearly, not just nominally, ahead of C and E on Ribeiro;
  it is not shown to beat H on either classifier, and nothing is shown to
  beat anything on the ResNet by this measure.

- **2026-12-27: dress rehearsal run - the exact final-test script, folds
  1-6 fit / 7,8 pretend-test, labeled a software test, not a result.**
  `scripts/31_final_test.py --mode rehearsal` /
  `results/31_final_test_rehearsal.json`. Checked and confirmed: row
  counts match the known fold sizes exactly (13,069 fit / 4,349 test);
  zero patient overlap between fit and test (11,271 vs 3,752 patients);
  per-diagnosis positive counts in range; Uni-G missingness counts tiny
  and consistent with the full-data numbers; every frozen threshold landed
  inside (0,1) in a plausible range (0.22-0.57); the pooled output table
  rendered correctly. Also surfaced the expected-precision effect directly,
  not just in theory: pooled G NET on this ~4,349-record slice is 31
  [6, 54] on Ribeiro (vs 150 [103, 196] on the full 17,418-record folds
  1-8) and 12 [−5, 28] on the ResNet (crossing zero, vs 53 [21, 85] on the
  full data) - same underlying effect, far wider interval, purely from the
  smaller test set. This number is the basis for `final_test_plan.md`'s
  new "Expected precision" section, not a separate guess.

- **2026-12-27: freeze package assembled, GO not yet given - three real
  gaps found and flagged, not silently worked around.** `final_test_plan.md`'s
  new "Freeze package" section. (1) The Ribeiro prediction CSV
  (`results/10_ribeiro_predictions_folds1to9.csv`) has never included fold
  10 - generating those predictions is itself part of unlocking folds
  9/10, needs a small, already-identified edit to
  `scripts/10_run_ribeiro_folds1to9.py` (add fold 10, pass
  `allow_fold10=True`), not written yet. (2) The ResNet has no predictions
  for folds 9/10 at all (its existing CSV is out-of-fold on folds 1-8 only,
  by construction) - scoring it on the real final test needs a **new**
  inference script loading `checkpoints/resnet/final.pt` with its saved
  normalization, not yet written. (3) H's frozen hyperparameters are an
  open item: the "Freezing procedure" table's rule (modal value of the 8
  original per-fold grid searches) can't actually be followed, because
  those searches' `best_params_` were never saved to disk, only their
  predictions - `scripts/31_final_test.py` substitutes a fresh nested grid
  search inside the fit folds instead, used in the rehearsal above, and
  this substitution needs Parth's confirmation (or the original modal
  value recovered) before `--mode real` is used for real. Model checksums
  (sha256, computed directly): Ribeiro `model.hdf5` =
  `93232c0dcecf2ac62cfa17758b86beb6bbf1fff36a4fb228f383b03af181a661`;
  ResNet `checkpoints/resnet/final.pt` =
  `11e4accc7c62a8a7d7a683205da317adeb2d8e30af5e35358e125b496feaa8ba`.
  Package versions pinned from this machine: torch 2.9.1+cu126,
  scikit-learn 1.7.1, pandas 2.3.1, numpy 2.3.1, scipy 1.15.3, wfdb 5.18.0.
  The one command, once gaps 1-3 are closed and Parth says GO:
  `python scripts/31_final_test.py --mode real --i-have-go-ahead`. The
  `frozen-v1` git tag is explicitly **not** created - waiting on GO.

- **2026-12-27: Parth's 8-item fix list applied to the freeze package -
  not GO yet, tag still not created, folds 9/10/Chapman still locked.**
  (1) `scripts/31_final_test.py` split into two subcommands, `freeze`
  (reads folds 1-8 only, saves every fitted model/threshold +
  sha256-checksummed `manifest.json`) and `score` (loads and
  checksum-verifies the frozen files, refuses on fold or patient overlap
  with the fit folds, fits nothing) - this is what lets the freeze step be
  committed and tagged `frozen-v1` **before** folds 9/10 are unlocked,
  reordering the tag from where it sat before (after the Chapman run) to
  before folds 9/10 are touched at all. (2) H's hyperparameters: the old
  "modal of 8 runs" rule (never actually recordable, since those runs'
  `best_params_` were never saved) is retired, replaced by one
  `GridSearchCV` run at freeze time, saved in `manifest.json`'s
  `H_best_params` with an explicit note of the change. (3) Three
  previously-missing scripts written and each reproduction-tested on
  already-unlocked folds 1-8/1-9 before being trusted:
  `scripts/32_predict_ribeiro_folds.py` (max|diff| 5e-7 vs
  `results/10_ribeiro_predictions_folds1to9.csv` on 50 sampled records),
  `scripts/33_predict_resnet_folds.py` (each of the 4 CV checkpoints
  tested on its own held-out fold pair, max|diff| 3.1e-5 to 6.4e-5 vs
  `results/23_resnet_oof_predictions_folds1to8.csv`; also confirms by
  reading `scripts/23_train_resnet.py` directly that the final model's
  `val_idx=None` run used no validation metric at all, so fold 9/10 played
  no part in it, including stopping), and
  `scripts/34_predict_wave_model_folds.py` (max|diff| 0.0 vs
  `results/03_wave_model_predictions_folds1to8.csv` on 20 sampled
  records). (4) Dress rehearsal rerun end to end with the new freeze/score
  split; numbers unchanged from before the refactor (pooled Ribeiro G NET
  31 [6, 54], ResNet G NET 12 [−5, 28]), confirming the split preserves
  correctness - `results/31_final_test_score_rehearsal_f1to6.json`. (5)
  Chapman section rewritten: NeuroKit2 removed (the wave model is already
  the tool, via the same-tool fit already validated); main
  success/partial/failure criteria stated, mirroring folds 9/10 (pooled
  NET of Ribeiro+G-lite vs A0, 95% interval above zero); record exclusion
  restated as "none needed" (Chapman, PTB-XL and LUDB are disjoint by
  country/institution, confirmed from that fact alone, not a label-file
  search) decided from the label file (`#Dx` + `ConditionNames_SNOMED-CT.csv`)
  for ground truth only; LBBB mapping flagged as possibly including
  fascicular block (Chapman's `LBBBB`/`LFBBB` share LBBB's SNOMED code);
  bootstrap restated as record-level, not patient-level, since Chapman's
  header has no patient-ID field distinct from the record id (confirmed
  against a real downloaded header, `WFDBRecords/01/010/JS00001.hea`) -
  flagged as a weaker independence guarantee than every other bootstrap in
  this plan, not glossed over; unit/lead-order/resampling confirmed
  against that same real header (500Hz, 5000 samples, lead order identical
  to PTB-XL's own, gain 1000/mV same convention as PTB-XL - no resampling
  and no lead reordering needed), also flagging a real contradiction in
  the PhysioNet page's own prose (separately claims "4.88µV/32-bit",
  which the real header does not match); the "read 5 records" test is
  reported as **blocked**, not run - no Chapman signal data exists on this
  machine yet. (6) Bug-handling rule changed: after folds 9/10 are
  unlocked, any bug (even one of the kinds already named as "a real bug")
  is now stop-and-tell-Parth-first, not auto-fix-and-redo. (7) The 10
  fixed / 10 broken example records are now chosen by `select_examples()`,
  a fixed-seed (42), without-replacement draw from each diagnosis's
  fixed/broken pool, capped at 10 - not picked by hand; confirmed in the
  rehearsal to cap correctly where a pool is smaller than 10 (e.g. 5
  broken for Ribeiro CLBBB). (8) Three wording fixes: removed the
  pre-written "C again underperforms G" example sentence; added that C
  (56) and G (53) overlap heavily and are not distinguishable on the
  ResNet, restricting "rules worse than raw measurements" to Ribeiro only;
  and corrected the ECGDeli QRS-bias direction - **the 2026-12-27 "corrected
  the wave-model-bias conclusion" entry above (same date, further up) is
  itself WRONG in one respect**: it describes ECGDeli's extra QRS
  disagreement as "the same direction" as the wave model's bias against
  Uni-G/12SL. It is not. Wave-minus-Uni-G/12SL is positive (wave reads
  wider than both); wave-minus-ECGDeli is negative (wave reads *narrower*
  than ECGDeli) - the sign of the wave model's own bias flips depending on
  which tool it is compared against (wider than Uni-G/12SL, narrower than
  ECGDeli), which is an opposite-direction finding, not "more of the
  same." The numbers in that entry are unchanged and correct; only the
  word "same direction" in its description of ECGDeli was wrong, now
  fixed in `final_test_plan.md`. Flagged here per this file's append-only
  convention rather than editing that entry in place. No code,
  hyperparameter, threshold, or design was changed by any of this - folds
  9, 10 and Chapman remain locked, and the `frozen-v1` tag is still
  **not** created.

- **2026-12-27: Chapman 5-record file-reading test run, passed - the
  dataset is on this machine after all, found under the original
  (read-only) `ECGenius-Ontology-CDSS` project, not downloaded fresh.**
  The Phase 0 inventory's 4,447-record count
  (`ECGenius-Ontology-CDSS/data/raw/physionet_test_set`) is confirmed
  real and in the expected format. 5 records, chosen by a fixed seed (42,
  not by hand), copied into this repo's own `data/raw/chapman_sample/`
  and read with `wfdb` (`scripts/35_chapman_file_read_test.py`): all 5
  pass every check - fs 500, 5000 samples (10s), 12 leads in exactly
  PTB-XL's own order, units mV, gain 1000/mV with baseline 0 (same
  convention as PTB-XL's `.dat` files), and fs already equal to the wave
  model's `TRAINED_FS` (no resampling needed). No `#Dx` field was read, no
  measurement or classifier was run, per Parth's explicit instruction -
  file reading only. This upgrades the "blocked" item in the previous
  entry's Chapman section to **done**; `final_test_plan.md` updated
  accordingly. Folds 9, 10 and Chapman scoring remain untouched; no freeze
  was run, no tag created.

- **2026-12-27: Parth's professor reviewed the plan - 6 more items, folds
  1-8 only, explicitly no method changes, freeze, tag or unlock.** All 6
  done; summary of each, with what the result actually showed (not just
  that it ran):

  1. **Diagnosis-wise tables + "possible harm" flags**
     (`scripts/36_diagnosis_wise_report.py`,
     `results/36_diagnosis_wise_report.json`): sensitivity, specificity
     (newly added - no earlier table had it), precision, F1, AUPRC,
     fixed/broken/net, macro-F1, and a paired bootstrap 95% CI for the
     CHANGE from A0 in sensitivity/specificity/precision/F1 (previously
     only net and AUPRC had CIs) - for A0/C/E/G/H/G-lite(wave), both
     classifiers, all three diagnoses. **Possible-harm flag** (sensitivity,
     F1 or net worse than A0 for that diagnosis, independent of the
     pooled result): clean almost everywhere on Ribeiro/CLBBB, but on
     Ribeiro/CRBBB, E, G and H are *all* flagged for a sensitivity drop
     even though their net is positive - net-positive does not mean
     nothing got worse for anyone. Far more flags on the ResNet
     throughout, including every system on ResNet/CRBBB. The same
     specificity/CI/flag fields were added to
     `scripts/31_final_test.py`'s `score` step itself (confirmed
     identical NET/AUPRC numbers before and after, in the rehearsal), so
     the real folds-9/10 run reports this the same way.
  2. **Measurement agreement** (`scripts/37_measurement_agreement.py`,
     `results/37_measurement_agreement.json`, Bland-Altman plots in
     `results/37_bland_altman/`): bias/95%-limits-of-agreement for
     PR/QRS/HR, wave model vs Uni-G and vs 12SL, overall and by the 7
     tracked diagnoses; proportional-bias regression confirms the
     disagreement **grows with the value** for all three quantities,
     both comparisons (p<0.05 throughout) - not a constant offset.
     Missing rate: wave model and Uni-G near-zero; 12SL's PR missingness
     is 9.27% (the same gap that made Uni-G the main source originally).
     **Impact 1**: 46.4% (vs Uni-G) / 47.4% (vs 12SL) of folds-1-8
     records cross the 120ms QRS clinical cut-off *only* because of the
     wave model's own bias - a large, concrete number, not an abstract
     bias statistic. **Impact 2**: for 1AVB and CRBBB, G-lite(wave)'s net
     gain falls monotonically as wave-vs-UniG disagreement rises and
     turns **negative** in the highest-disagreement third for both (CRBBB's
     high-disagreement interval is the only one of 6 diagnosis x classifier
     groups in this whole project sitting entirely at or below zero);
     **CLBBB does not show this pattern** (reported as the honest
     exception, not smoothed over). Wave model not corrected or retrained.
  3. **Cardiologist review pack** (`scripts/38_cardiologist_review_pack.py`,
     `results/38_cardiologist_review/`): 70 records (1AVB: 10 TP/10 FP/10
     FN/10 unlabelled-unflagged-PR>200ms; CRBBB, CLBBB: 5 TP/5 FP/5 FN
     each), chosen from G's own folds-1-8 OOF prediction vs the PTB-XL
     label, fixed seed 42. Rendered as 70 anonymized 12-lead images in one
     shuffled order, a blank answer form, and a **separate** answer key
     never meant for the reviewer. **49/70 (70.0%) are PTB-XL
     `validated_by_human = True`** - the other 30% carry only the
     standard automated validation; reported as context, per the label
     rule below, not used to weight anything.
  4. **Statistics**: re-proved (not re-asserted) patient separation at
     every split - `scripts/39_patient_separation_check.py` checks all 45
     fold-pairs among all 10 PTB-XL folds directly and finds 0 sharing any
     patient; since every CV level in this project (outer, inner,
     threshold selection) partitions along those same whole-fold
     boundaries, this one fact covers every level at once. ResNet's own
     validation-split assertion (already run) cited, not redone.
     Documented explicitly that the bootstrap, while patient-level and
     paired with the same draws for every method, **does not capture
     retraining variation** - it resamples one already-fitted model's
     predictions, never refits, so every interval in this project is a
     lower bound on true uncertainty, not the full picture. Added effect
     sizes with intervals (`scripts/40_effect_sizes.py`,
     `results/40_effect_sizes.json`, a pure rescaling of
     already-bootstrapped net - no new fitting or resampling): Ribeiro
     pooled, G removes 15.9% of A0's own errors (95% CI [10.9, 20.8]),
     8.61 net per 1,000 ECGs [5.91, 11.25] (2.87 per 1,000
     ECG-diagnosis decisions [1.97, 3.75] - see the units fix below);
     smaller effects throughout on
     the ResNet (G-lite(wave) at exactly 0.0 there). Method-to-method
     comparisons (G vs C/E/H, etc.) restated explicitly in
     `final_test_plan.md` as secondary and as **several** comparisons,
     not one.
  5. **Label rule**: added to `final_test_plan.md` - the main test scores
     against the original PTB-XL labels only; the cardiologist pack is
     reported separately and never changes a label, cut-off, or method.
  6. **Freeze list confirmed, and one real gap closed**: weights
     (Ribeiro `model.hdf5`, ResNet `final.pt`), preprocessing
     (`ribeiro_convert.py`), measurement extraction (`unig_features.csv`,
     the wave-model CSV, the wave model's own pipeline code), and
     evaluation code (`scripts/31_final_test.py` itself) were **not** all
     checksummed before this review - only the output artifacts were.
     Added an `input_checksums` block to `manifest.json` at freeze time
     covering all of them (hyperparameters and cut-offs were already
     covered). Confirmed via the rehearsal that adding this changes no
     scoring number.

  No method was changed, nothing was fit differently, no freeze was run
  for real, no tag was created, and folds 9/10/Chapman remain locked -
  every item above is folds-1-8-only analysis or additive reporting.

- **2026-12-27 (later the same day) - Parth's professor reviewed the plan
  again, "approved with fixes," 6 more items, this time ending in the
  real freeze:**
  1. **Units bug found and fixed**: the "2.87 net per 1,000 ECGs" figure
     from the first review was actually per 1,000 ECG-*diagnosis*
     decisions (pooled net sums 3 diagnoses per ECG). `scripts/40_effect_sizes.py`
     now reports both, correctly labeled: pooled G on Ribeiro is **8.61
     per 1,000 ECGs** [5.91, 11.25] (2.87 per 1,000 decisions [1.97,
     3.75] is the real, smaller, differently-defined quantity).
     `final_test_plan.md` and this file's prior entry corrected to match.
  2. **Equal-sensitivity secondary analysis added**: `scripts/31_final_test.py`
     now gives G a second threshold at freeze time, chosen inside the fit
     folds to match A0's own fit-fold sensitivity, and reports it
     separately at score time (`G_equal_sensitivity`: specificity,
     precision, false alarms removed vs A0, real cases lost vs A0, each
     with a bootstrap CI) - never touching G's main threshold, the main
     test, or any pooled/possible-harm number. Confirmed in the
     rehearsal: every diagnosis's equal-sens threshold landed in (0.23,
     0.60), every achieved sensitivity within 0.04 of its target.
  3. **RBBB (CRBBB) trade-off written as counts, full ResNet table
     included**: `scripts/36_diagnosis_wise_report.py` now also reports
     the four fixed/broken sub-counts (missed case now caught, false
     alarm now quiet, real case now missed, new false alarm), not just
     the net total. Clearest example: Ribeiro G trades 26 real CRBBB
     cases newly missed for 62 false alarms newly quieted (net +42); on
     the ResNet, C's trade-off (12 cases lost for 14 alarms quieted) is
     net-negative outright.
  4. **Limitations section added**, stating plainly what was already
     found but not labeled as a limitation: ~46-47% of records cross the
     120 ms QRS threshold only because of the wave model's own bias; G-lite's
     net gain falls, and for 1AVB/CRBBB turns negative, where the wave
     model and Uni-G disagree most.
  5. **All tests re-run (17/17 passed) and one final freeze + score
     rehearsal re-run on folds 1-6/7-8** with every change above in
     place. Every NET/AUPRC number came back byte-identical to the prior
     rehearsal (Ribeiro G net 31 [6,54], ResNet G net 12 [-5,28]),
     confirming the round's changes are additive only. (First attempt at
     this rehearsal hit a `MemoryError`/`BrokenProcessPool` in H's grid
     search from running two heavy background jobs - including the
     script 36 rerun - at the same time; re-run alone, it passed clean.)
  6. **Real freeze, folds 1-8, tag `frozen-v1`** - see the entry
     immediately below for the tag, checksums, and saved cut-offs.
     Folds 9/10 and Chapman remain locked; this entry's items 1-5 are the
     gate that had to pass before the freeze ran, per the professor's
     explicit instruction.

  Mid-task, a request arrived to replace the cardiologist pack's
  `answer_form.csv` with a clearer `Answer_sheet.xlsx` (separate Yes/No/
  Unsure dropdown per diagnosis instead of one ambiguous "present/absent"
  column) - same 70 ECGs, same order, verified clean of any label/record-
  ID/model-result leak in the file, images, filenames or metadata
  (`scripts/41_answer_sheet_xlsx.py`).

  **The real freeze ran, was committed, and was tagged `frozen-v1`**
  (commit `3af43cb`, built from commit `861929f`): `python
  scripts/31_final_test.py freeze --tag frozen-v1 --fit-folds
  1,2,3,4,5,6,7,8`. Every system fit once on all of folds 1-8, saved to
  `results/freeze/frozen-v1/*.joblib` with `manifest.json`'s checksums,
  H's best params, and `input_checksums`. **Nothing was scored - no test
  fold was read, folds 9/10 and Chapman remain locked, per the explicit
  "STOP there" instruction.** Cut-offs and the equal-sensitivity
  thresholds are recorded in each `.joblib`'s artifact dict and were
  shown to Parth directly, not just referenced.

- **2026-12-27 (same day, Part A of Parth's next message) - two real
  gaps found in `frozen-v1` before any folds-9/10 work, closed without
  touching `frozen-v1` itself:**
  1. **ResNet + G-lite(wave) had no saved cut-off**, even though
     `final_test_plan.md` already reports ResNet+G-lite(wave) results on
     folds 1-8 (from the CV-based scripts 29/36, which never had this
     restriction). Root cause: `load_fit_frame()` in
     `scripts/31_final_test.py` only loaded wave-model measurements
     `if label == "ribeiro"` - an arbitrary restriction left over from
     early work, since the wave model's PR/QRS/HR readings are
     ECG-derived, not classifier-derived, and the exact same
     `results/03_wave_model_predictions_folds1to8.csv` applies to both.
     Fixed by removing the restriction; `cmd_score`'s `systems_present`
     also no longer excludes `G_lite_wave` for the ResNet.
  2. **Checksums were missing** for the wave-delineation model's own
     trained weights (`ecgenius-wp5/results/resunet_ludb_best.pt` -
     previously only its pipeline *code* was checksummed, not the
     weights that code loads), the ResNet's preprocessing
     (`scripts/22_build_signal_cache.py`, which `scripts/33`'s own
     signal-loading explicitly mirrors), and the three folds-9/10
     prediction scripts (`scripts/32/33/34`) that the next part of this
     review will actually run. 15 `input_checksums` entries now, all
     resolved, none missing.
  3. **Confirmed nothing old changed**: froze a fresh tag `frozen-v1.1`
     on folds 1-8 and diff-checked every threshold against `frozen-v1`
     directly (not just by eye) - all of A0/C/E/G/H and Ribeiro's
     G-lite(wave) and every equal-sens threshold came back byte-
     identical; Ribeiro's three `.joblib` files hashed identically too.
     Only the ResNet's three `.joblib` files changed (new `G_lite_wave`
     key added), with plausible new cut-offs (0.29-0.41).
  4. **Tests re-run (17/17 passed)** and the **freeze+score rehearsal
     re-run on folds 1-6/7-8** with everything above in place: every old
     number byte-identical again (Ribeiro G net 31 [6,54], ResNet G net
     12 [-5,28]); the new ResNet G-lite(wave) pooled net on this small
     rehearsal slice is -5 [-13,3] - crosses zero, consistent with the
     already-known finding that G-lite's correction does not replicate
     on the ResNet.
  5. **Real freeze, folds 1-8, tag `frozen-v1.1`** - `frozen-v1` was
     **not** moved, deleted, or overwritten; both tags exist, `frozen-v1.1`
     is the version carried forward. Nothing was scored in this step
     either - still no test fold read, folds 9/10/Chapman still locked.

- **Bug found after folds 9/10 were unlocked, before any score was run: `cmd_score`
  had no routing to the new folds-9/10 prediction files.** Timeline, exactly as it
  happened:
  1. Professor's third review approved Part A (above) and gave a GO for Part B:
     unlock folds 9/10, run the tested prediction scripts, sanity-check, score once,
     commit immediately, no reruns.
  2. Folds 9/10 were unlocked for real: `scripts/32/33/34` were run with
     `--folds 9,10 --allow-fold9 --allow-fold10`, producing
     `results/32_ribeiro_predictions_folds910.csv`,
     `results/33_resnet_predictions_folds910.csv`,
     `results/34_wave_model_predictions_folds910.csv` (4,381 rows each: 2,183 fold 9 +
     2,198 fold 10). Row counts, ecg_id overlap between the three files, and missing
     values were all checked and passed - **no score, metric, label comparison, plot
     or summary of prediction quality was computed or viewed at this point or at any
     point after it, until the real score run described below.**
  3. While preparing to run `cmd_score --test-folds 9,10`, it was noticed that
     `load_fit_frame()` still hardcoded `RIBEIRO_CSV`/`RESNET_CSV`/`WAVE_CSV` - the
     folds-1-8(-9) files - regardless of which folds were requested. For a folds-9/10
     request this would have silently used the wrong file: `RIBEIRO_CSV` is named
     `..._folds1to9.csv` and has no fold-10 rows at all, and the ResNet/wave CSVs are
     the folds-1-8 training-time files, never meant to cover folds 9/10. A real score
     run would have failed outright (fold 10 missing) or, worse, could have silently
     scored against incomplete/wrong data.
  4. **Process error**: the fix for this (new `RIBEIRO_CSV_910`/`RESNET_CSV_910`/
     `WAVE_CSV_910` constants, selected by a `folds9or10` flag) was written before
     stopping to tell Parth - this violates `final_test_plan.md`'s explicit rule that
     any bug found during or after folds 9/10 are unlocked must stop work and get
     Parth's decision before any fix or rerun. Caught by re-reading that rule while
     writing the fix. Work stopped immediately: no score had been run, no refreeze
     had been done, only the fix itself (and a syntax check) existed at that point.
     This was reported to Parth as an own process violation, with explicit written
     confirmation that no fold-9/10 score/label comparison/plot/summary had been
     produced or seen.
  5. **Parth's decision**: fix accepted, specifically because no fold 9/10 score had
     been calculated or seen, conditioned on: written confirmation of the above;
     a full diff of `scripts/31_final_test.py` since `frozen-v1.1` touching only file
     selection and new checks; hard stops for wrong record counts (2,183/2,198),
     duplicate/missing/extra ecg_id, dropped/added join rows, and Ribeiro/ResNet/
     wave/Uni-G/label ecg_id-set mismatches; a synthetic routing test (relabel already-
     unlocked fold-7/8 rows as pretend fold 9/10, reuse the already-trusted
     `rehearsal_f1to6` artifacts, confirm the result reproduces the real folds-7/8
     rehearsal exactly, and confirm a deliberately-dropped row is caught and stops
     the run); a sweep of the rest of the script for any other fixed-fold assumption;
     and confirmation that every frozen threshold is unchanged, under a new tag
     `frozen-v1.2` (keeping `frozen-v1` and `frozen-v1.1`).
  6. All of the above were done and verified: `verify_source_integrity`,
     `verify_coverage`, `verify_bounded_coverage` (the last one specifically because
     a hard zero-tolerance check on Uni-G's known, already-documented small missing-
     record gap - not a bug - would have wrongly stopped every run; see
     `final_test_plan.md`'s "4 records already known to be absent from Uni-G's output
     entirely") and a cross-label ecg_id-set check were added; `scripts/42_test_folds910_routing.py`
     reproduced the real folds-7/8 rehearsal exactly from synthetic fold-9/10-labeled
     fold-7/8 data, and separately confirmed a dropped row raises `SourceIntegrityError`
     and stops the run; 17/17 tests passed; the freeze+score rehearsal (folds 1-6/7-8)
     was re-run and every number matched every prior rehearsal run exactly; froze a
     fresh tag `frozen-v1.2` on folds 1-8 and confirmed, by direct byte comparison (not
     just by eye), that all 6 `.joblib` artifacts (every threshold, equal-sensitivity
     cut-off, and hyperparameter for both classifiers) are byte-identical to
     `frozen-v1.1`, and that every `input_checksums` entry except the evaluation
     script itself (which necessarily changed, since it contains the fix) is
     unchanged. `frozen-v1` and `frozen-v1.1` were not moved, deleted, or overwritten.
  7. Folds 9/10 remain unlocked (as authorized) but, as of this entry, still
     unscored - no `cmd_score --test-folds 9,10` run has happened yet.

- **Real final test run, folds 9+10, frozen-v1.2 - MAIN CRITERION PASSED.**
  Committed `912a7d1` (combined, run once, no reruns/changes on this result)
  and `f023469` (fold-9-only / fold-10-only supplementary breakdowns, same
  frozen artifacts, no rescoring). Full numbers in
  `reports/14_final_test_folds910.md`. Ribeiro, G vs A0, pooled net on folds
  9+10 combined (n=4,381 ECGs): **25, 95% CI [5, 47]** - entirely above
  zero, the pre-stated success criterion. **Corrected units** (professor's
  fourth review, 2026-12-27): development rate for Ribeiro+G on folds 1-8 is
  **8.6 per 1,000 ECGs / 2.87 per 1,000 decisions**
  (`results/40_effect_sizes.json`), not 10.8 as first mis-stated in chat; the
  test result (5.71 per 1,000 ECGs / 1.90 per 1,000 decisions) is **about
  two-thirds** of the development rate, not a fifth. Additional pooled
  statistics (G vs C/E/H net difference, pooled macro-F1 change from A0,
  pooled equal-sensitivity totals, all with bootstrap CIs) were recomputed
  from the already-frozen `frozen-v1.2` artifacts and the already-scored
  folds-9/10 data with no refit, no rescoring and no threshold change
  (`scripts/43_folds910_report_stats.py`, committed `fe92aca`) and
  cross-checked to reproduce the committed score file's net/CI exactly
  before being trusted.
  - **G vs H: neither method is consistently better - two wording
    corrections** (professor, 2026-12-27, after the first report draft):
    (1) H did **not** tend to beat G on development data - on folds 1-8,
    G minus H was +30 [-5, 66] on Ribeiro and +13 [-20, 43] on the ResNet,
    both crossing zero. The order reversed on the final test (G minus H:
    -13.7 [-30,0] Ribeiro, -11.2 [-27,5] ResNet), but development already
    showed no reliable advantage either way, and **G was the pre-specified
    method** going into this test, not H. (2) The ResNet's AUPRC result is
    **not an unexplained inconsistency**: net gain and F1 improved at the
    chosen cut-offs, but AUPRC did not (-0.011 [-0.034,0.009], crosses
    zero), and there was no clear gain with cut-offs matched on development
    data (9 false alarms removed [-8,26], pooled - also crosses zero).
    This suggests a **cut-off effect rather than better discrimination**.
    For Ribeiro, AUPRC improved (+0.055 [0.022,0.086]) and false alarms
    fell with matched cut-offs (24 removed [8,42], pooled), which supports
    **better discrimination**, not just a better-chosen threshold.
  - Folds 9 and 10 separately: Ribeiro G net=7 [-8,21] (fold 9 alone,
    crosses zero) / 18 [2,33] (fold 10 alone, clears zero); ResNet G
    net=7 [-6,19] / 26 [11,42]. Each single fold is about half the combined
    test set and carries a correspondingly wider, less precise interval -
    fold 9 crossing zero reflects that lower precision, not evidence that
    the folds differ in some real way.
  - Harm flags (sensitivity or F1 down vs A0) appear on nearly every
    diagnosis/method/classifier combination, same pattern as development;
    C is net-negative on CRBBB for both classifiers on this held-out test.
    Reported plainly, not explained away, per CLAUDE.md.
  - Chapman-Shaoxing has not been started.

- **Chapman-Shaoxing preparation, no scores (professor's fourth review,
  Part B), tagged `chapman-ready`.** Committed `86959ff` (unrelated
  `.gitignore` fix, see below) and `972ea1c` (loader + tests). No download
  was needed: the full 4,447-record, 528 MB Chapman-Shaoxing/Ningbo set was
  already present at the read-only `ECGenius-Ontology-CDSS/data/raw/
  physionet_test_set` source - the exact set `final_test_plan.md`'s
  Chapman section is already written against (its "reading 5 records"
  paragraph). Copied into this repo's own `data/raw/chapman/` (gitignored).
  Wrote `src/data/chapman_loader.py` (hard-validates fs/sig_len/n_sig/lead-
  order/units/gain convention, raises `ChapmanRecordError` rather than
  silently accepting a bad file) and tested it on 5 records including a
  real run through the wave model (`scripts/44_chapman_loader_test.py`,
  all passed) and on the full scoring path - Chapman-format file read ->
  wave-model measurement -> Ribeiro inference -> frozen G-lite(wave) -
  using 30 stand-in files built from real, already-unlocked folds-7/8
  records repackaged in Chapman's own WFDB format
  (`scripts/45_chapman_scoring_path_test.py`). Checked per-record, per-
  diagnosis against the already-committed folds-1-8 results: wave
  measurements matched exactly (0.0 diff), Ribeiro score matched to 5e-7
  (floating-point noise), G-lite(wave) predictions had zero mismatches
  across 30 records x 3 diagnoses - PASSED. A corrupted header was caught
  and listed, not silently skipped. All 6 frozen `frozen-v1.2` files still
  match their own manifest checksums - **nothing about the frozen models
  or cut-offs changed**. 17/17 tests still pass.
  - **Unrelated repo-hygiene bug found and fixed in passing**: the
    `.gitignore` rule `data/` (no leading slash) matched any directory
    named `data` anywhere in the tree, not just the top-level raw-data
    folder - this silently excluded `src/data/*.py` from every commit in
    this project's history, including `folds.py` (the fold-9/10 lock
    mechanism itself), `ptbxl_loader.py`, `ptbxlplus_loader.py` and
    `banned.py`. Found while adding `chapman_loader.py` and noticing
    `git status` did not show it. Fixed by anchoring to `/data/`; all of
    `src/data/*.py` is now committed (`86959ff`). No code in those files
    was changed - this is a version-control gap closed, not a logic fix.

- **Not GO on the 4,447-record subset; switched to the full PhysioNet
  `ecg-arrhythmia` 1.0.0 release (professor's fourth review), tagged
  `chapman-ready-v2`.** This was still a pre-test decision - no Chapman
  score had been seen. **Reason stated in advance, as instructed: the
  4,447-record subset's selection within the larger Chapman-Shaoxing/
  Ningbo collection cannot be verified from anything in this repo or the
  read-only source it was copied from, and it may have been chosen (by
  whoever first made that copy) in a way that under-represents positives.**
  The counts below confirm the concern was reasonable, though not because
  the subset's rates were wrong - its own ground truth labels are real -
  but because the full set gives far more positive cases to estimate the
  main result's precision from.
  - **Item 1 - label-only positive counts, both sets, labels only, no
    model involved:**

    | Diagnosis | 4,447-subset (rejected) | Full 45,152-record set |
    |---|---|---|
    | 1AVB (270492004) | 128 (2.88%) | 1,140 (2.52%) |
    | RBBB (59118001) | 55 (1.24%) | 649 (1.44%) |
    | LBBB (164909002) | 16 (0.36%) | 240 (0.53%) |

    The full set has 9-15x more positive cases per diagnosis in absolute
    count, despite a similar or slightly lower rate - it is the far
    better choice for a precise external-test estimate.
  - **Item 2 - download and checksums.** Exact download size 2,498,709,074
    bytes (2.33 GB); free disk space before download was 45,106,569,216
    bytes (42.0 GB) - comfortably enough (download + extracted ~= 7.5 GB).
    Downloaded from PhysioNet (`physionet.org/content/ecg-arrhythmia/
    get-zip/1.0.0/`, no login required), extracted to
    `data/raw/chapman_full/` (45,152 `.hea` + 45,152 `.mat` files,
    confirmed by exact count). **All 90,759 entries in the official
    `SHA256SUMS.txt` verified: ok=90,759, mismatched=0, missing=0.**
  - **Item 3 - exclusion rules, fixed before any record was read for this
    purpose** (`configs/chapman_exclusion_rules.yaml`, committed in this
    same commit, before the counts below were produced): include every
    readable 12-lead/10 s/500 Hz record; exclude (whole record, not just
    the bad lead) a file that cannot be parsed as WFDB (`unreadable_file`),
    one whose shape/format does not match the declared convention
    (`wrong_shape`), one with a flat (zero-range), NaN/Inf, or implausibly
    large (>20 mV) lead (`flat_or_invalid_lead` - no per-lead drop or
    fill, since both models need all 12 leads together and there is no
    established per-lead-drop convention anywhere else in this project),
    and every record after the first in a group of byte-identical 12-lead
    signals (`exact_duplicate_signal` - lexicographically first record ID
    in each group is kept). Counted by running these rules alone, with no
    model loaded, over the full set (`scripts/47_chapman_exclusion_
    counts.py`, output `results/47_chapman_exclusion_counts.txt`):

    | Reason | Count | % of 45,152 |
    |---|---|---|
    | included | 43,366 | 96.04% |
    | flat_or_invalid_lead | 1,697 | 3.76% |
    | exact_duplicate_signal | 87 | 0.19% |
    | unreadable_file | 2 | 0.00% |
    | wrong_shape | 0 | 0.00% |

    The flat-lead exclusions are almost all a V6 (and other precordial)
    disconnection/saturation pattern, a known data-quality issue in this
    release, not a bug in the check. The 2 unreadable files
    (`JS01052`, `JS23074`) both fail with the same malformed-header
    pattern (the record line's leading character and the newline before
    the first signal line are both missing in the raw PhysioNet file) -
    a real anomaly in the official release, not a loader defect: confirmed
    the loader raises `ChapmanRecordError` rather than silently misreading
    either file.
  - **Item 4 - no patient ID.** Chapman's header (`#Age #Sex #Dx #Rx #Hx
    #Sx`, same convention in the full release as in the subset) carries no
    field distinct from the record ID itself. Confidence intervals on the
    Chapman result are therefore computed **by record**, not by patient -
    already stated in `final_test_plan.md`'s "Bootstrap without patient
    IDs" section, re-confirmed here to still hold for the full release's
    header format.
  - **Item 5 - expected run time, save-and-resume.**
    `scripts/46_chapman_measure_and_predict.py` processes records in
    `CHUNK_SIZE=200` chunks: the wave model is called per record (its own
    API, ~337 ms/record, not the bottleneck); Ribeiro and the ResNet are
    batched once per chunk, not called per record - a profiling run found
    calling Keras's `model.predict()` one record at a time costs ~20.5 s
    per call versus ~22 ms/record batched, a ~900x difference from per-
    call retracing overhead, not real compute cost; calling it per record
    as first written would have made the full run take an estimated
    7-8 days instead of hours. **Measured rate on the real full run,
    steady after the first two chunks: 5.8 records/s, giving an expected
    total run time of about 130 minutes (~2.2 hours)** for all 45,152
    records (only the 43,366 included records reach the wave model and
    classifiers; excluded records are skipped by the fast, model-free
    checks first). Progress is written and flushed to
    `results/46_chapman_predictions.csv` / `results/46_chapman_
    exclusions.csv` after every chunk, and a restart skips every record
    already present in either file - confirmed correct (including exact-
    duplicate detection, which is rebuilt from the predictions file's own
    `signal_sha256` column, not kept only in memory) with a crash-mid-
    chunk resume test before this run.
  - **Item 6 - GIT GAP.** The `.gitignore` bug above meant `src/data/*.py`
    - including `folds.py`, the fold-9/10 lock mechanism itself - was
    absent from every previously tagged commit (`frozen-v1`, `frozen-
    v1.1`, `frozen-v1.2`, `chapman-ready`), a real reproducibility gap in
    those tags that cannot be fixed retroactively (git tags are append-
    only), only closed going forward. **Re-confirmed with the code now
    actually committed**: re-ran `freeze --fit-folds 1,2,3,4,5,6` then
    `score --test-folds 7,8` with the current repository state and
    compared the resulting score JSON, field by field, against the
    already-committed `results/31_final_test_score_rehearsal_f1to6.json`
    - **identical (tag name aside)**. Folds 9 and 10 were not touched.
  - **Item 7 - final loader, re-tested, checksums unchanged.**
    `src/data/chapman_loader.py` now defaults to the full set
    (`data/raw/chapman_full`) and supports its real nested
    `WFDBRecords/<xx>/<yyy>/*.hea` layout via a cached record-id index,
    alongside the old flat `records/*.hea` layout (still reachable
    explicitly, for the item-1 subset comparison only). Re-ran
    `scripts/44_chapman_loader_test.py` (5-record loader test, including a
    real wave-model run) and `scripts/45_chapman_scoring_path_test.py`
    (30 stand-in files built from real folds-7/8 records in genuine
    Chapman WFDB format) against this final loader - **both still PASS**,
    exact reproduction of the known folds-7/8 results, corrupted header
    still caught and listed. **All 15 `frozen-v1.2` input checksums and
    all 6 frozen joblib artifacts re-verified unchanged.**
  - All 7 items passed -> **GO**, per the professor's own stated
    condition. The real measure-and-predict run on the full 45,152-record
    set started immediately after this commit; its own result (main:
    Ribeiro + G-lite; secondary: ResNet + G-lite, success rule from
    `configs/chapman_decision_rule.yaml`) is reported separately, once it
    finishes, as its own dated entry - not folded into this one, so this
    entry records only the gate, not the outcome.

- **Chapman-Shaoxing/Ningbo external test result, full 45,152-record
  release, 43,366 included records - run once, `frozen-v1.2`, nothing
  retuned.** Full report: `reports/15_chapman_external_test.md`. Numbers:
  `results/48_chapman_score.json`.
  - **Main (Ribeiro + G-lite(wave)): pooled NET = -136, 95% CI
    [-190, -83] - entirely below zero. FAILURE**, by the pre-stated
    criterion in `final_test_plan.md`. AUPRC fell on all three diagnoses
    (clearly on 1AVB: -0.128 [-0.151,-0.104]); macro-F1 fell, CI entirely
    below zero (-0.021 [-0.035,-0.009]); at cut-offs matched to
    development-data sensitivity, G-lite(wave) produced **more** false
    alarms, not fewer (-87 [-128,-47] "removed", i.e. worse) and missed
    **133 more** real cases than A0 (95% CI [101,172], entirely positive).
    Every supporting metric points the same way: a real loss on this
    external population, not a borderline or cut-off-only result.
    **This is reported plainly, as CLAUDE.md requires - no retry, no
    retuning, no new cut-off.** `configs/chapman_decision_rule.yaml`'s
    `not_included` clause and the standing external-test-only rule both
    forbid revisiting this.
  - **Secondary (ResNet + G-lite(wave)): pooled NET = 205, 95% CI
    [152, 258] - entirely above zero. Numerically SUCCESS**, but
    macro-F1 fell (CI entirely below zero, -0.011 [-0.019,-0.003]) and
    AUPRC improved on only one of three diagnoses (1AVB: +0.025
    [0.019,0.030]; CRBBB and CLBBB both fell, CIs entirely negative). At
    matched cut-offs, false alarms fell genuinely (169 [132,208]) but
    real cases lost also rose (45 [29,62]) - a real trade, not a free
    gain. **Reported, per the earlier wording correction on the folds-
    9/10 ResNet result, as a cut-off effect (a sensitivity-for-
    specificity trade), not a demonstrated discrimination improvement.**
  - No patient ID in Chapman's header (confirmed again for the full
    release): all intervals above are a 95% bootstrap CI **by record**
    (1,000 draws, seed 42), not by patient.
  - One number needed for the matched-cut-offs check was never computed
    at freeze time: G_lite_wave's own equal-sensitivity threshold (the
    `G` system has one, `G_lite_wave` never did, since `cmd_freeze` did
    not pass `return_oof=True` for it). Recomputed in
    `scripts/48_chapman_score.py` by re-running the IDENTICAL already-
    frozen fit procedure (same seed, same nested GroupKFold, same
    folds 1-8) - not a new choice, not new data, and nothing Chapman-side
    feeds into it.
  - This closes the Chapman-Shaoxing work for this project, per the
    professor's fourth review: "Commit immediately, report every
    diagnosis with harm flags, AUPRC and matched cut-offs, then stop."

- **2026-12-27 - Chapman post-hoc diagnostics (professor's fifth review:
  "Diagnostic checks on Chapman. No refit, rescoring, new cut-offs or
  fixes. The committed result stands."). Explains the already-committed
  result; changes nothing in it.** Script: `scripts/49_chapman_diagnostics.py`.
  Numbers: `results/49_chapman_diagnostics.json`. Full writeup:
  `reports/16_chapman_diagnostics.md`. Re-verified `frozen-v1.2`'s
  checksums before running, and cross-checked its own fixed/broken
  breakdown against the committed `results/48_chapman_score.json` -
  matched exactly.
  - **Baseline AUROC (item 1):** A0's AUROC on Chapman is close to, or
    (Ribeiro 1AVB) above, its PTB-XL folds-1-8 value for 1AVB and CRBBB -
    plausible, the raw classifiers still discriminate. CLBBB AUROC drops
    from 0.998 (PTB-XL) to ~0.90-0.89 on both classifiers - a real,
    diagnosis-specific discrimination loss. **Likely cause, not proven:**
    Chapman's LBBB SNOMED code (164909002) bundles true LBBB with
    narrower-QRS fascicular-block variants, a caveat already on record in
    `final_test_plan.md`.
  - **Signals (item 2):** Einthoven/Goldberger identities (aVR/aVL/aVF
    from I/II) hold almost perfectly in both a 1,000-record Chapman
    sample and a 1,000-record PTB-XL folds-1-8 sample (corr >0.999 in
    both) - no lead-order or polarity bug in either dataset, ruling that
    out as an explanation. Chapman's precordial leads (V2-V6) run 10-30%
    higher in amplitude than PTB-XL's, and its signals are measurably
    noisier (relative RMSE on the identity check 1.6-2.5% vs PTB-XL's
    0.4-0.5%) - a real device/population difference, though not one that
    feeds G-lite's inputs (PR/QRS/HR) directly.
  - **Measurements (item 3):** the expected clinical direction holds in
    both datasets for every diagnosis (PR longer in 1AVB, QRS wider in
    RBBB/LBBB) - the rule's premise is not violated on Chapman. But the
    baselines differ: Chapman's non-1AVB PR median is 160ms vs PTB-XL's
    174ms; Chapman's CLBBB-positive QRS median is 164ms vs PTB-XL's
    190ms. **Likely cause, not proven:** G-lite(wave)'s PTB-XL-fit
    decision boundary, built on PTB-XL's measurement scale, plausibly
    misplaces on Chapman's shifted scale even though the clinical
    direction is unchanged - this is reasoned, not independently
    confirmed (would need a refit-on-Chapman ablation, which
    `configs/chapman_decision_rule.yaml`'s `not_included` clause forbids).
  - **Exclusions (item 4):** the 1,786 excluded records were not
    disproportionately diagnosis-positive - loss rates were 1.49% (1AVB),
    0.62% (CRBBB), 0.83% (CLBBB), all at or below the overall 3.96%
    exclusion rate. Ruled out as an explanation.
  - **Labels (item 5):** Chapman's prevalence is lower than PTB-XL's for
    all three diagnoses, most severely CLBBB (0.55% vs 2.46%, 4.5x lower)
    - mechanically lowers achievable AUPRC at matched discrimination,
    independent of any real degradation.
  - **Where it failed (item 6), the strongest finding:** decomposing the
    already-known fixed/broken totals into missed-case vs false-alarm
    counts shows, for ResNet, **zero** previously-missed 1AVB or CRBBB
    cases were ever caught - its entire positive net on both of its
    net-positive diagnoses is false-alarm removal (302 and 165 cases)
    bought with 105 and 42 newly-missed true cases. This is a direct,
    proven count, not an inference from aggregate metrics, and it
    confirms the "sensitivity-for-specificity trade, not a discrimination
    gain" framing already used for ResNet in `reports/15`. Ribeiro's
    dominant failure term (1AVB, net -151) breaks in both directions at
    once (113 new misses AND 182 new false alarms), unlike ResNet's
    one-directional trade.
  - The committed FAILURE/SUCCESS-as-cutoff-trade verdicts in
    `reports/15` are unchanged by this report. Per the professor's
    instruction and `configs/chapman_decision_rule.yaml`, nothing is
    refit, rescored, or re-cut from this analysis.

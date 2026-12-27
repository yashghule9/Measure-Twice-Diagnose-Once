# Progress checklist

Ticked as work is completed. See the build-plan PDF for full task text; this
tracks the version actually being followed (overridden in places by Parth's
explicit instructions — see `PAPER_NOTES.md`).

## Phase 0 — Look before building
- [x] 0.1 Inventory of code, models, KB files, saved predictions (delivered in chat)
- [x] 0.2 7 ECG pattern nodes, node/edge types, 35-node count confirmed
- [x] 0.3 "palpitations" node location found (second graph, not the 35-node ontology)
- [x] 0.4 Classifier training-data check — see Step 1 below
- [x] 0.5 New repository created (this one), `.gitignore`, `CLAUDE.md`, `PROGRESS.md`

## Step 1 — Verify LightV2 (read-only)
- [x] Starting/"ft" weights traced as far as git history allows
- [x] Combined-dataset (CinC2020/21) exposure checked
- [x] Exact class names for 1AVB / LBBB-equivalent / RBBB confirmed
- [x] Complete-vs-incomplete RBBB separation checked
- [x] `ptbxl_mapping.py` SUPERSEDED reason confirmed from its own docstring
- [x] Original Chapman split recovery attempted
- [x] Verdict: **DOCUMENTED ONLY, not CONFIRMED** → LightV2 excluded (Parth's rule)
- See `reports/00_lightv2_verification.md`

## Phase 2 — Prepare the data
- [x] 2.1 Download PTB-XL 1.0.3 + PTB-XL+ 1.0.1 (size/space reported; PTB-XL+ extraction
      corrupted by a race I caused, redone and verified by checksum)
- [x] 2.2 Real column names for PR/QRS/QT/QTc/RR confirmed from `feature_description.csv`
      and the actual CSV headers (12SL and Uni-G both use canonical "Global" names)
- [x] 2.3 Join on ECG id, check duplicates/lost rows — 0 duplicates in any source;
      Uni-G missing 4/21,799 records entirely, 12SL/ECGDeli have all rows
- [x] 2.4 Positive label definition (scp_codes present; likelihood ≥50 side check) —
      found rhythm codes (AFIB, SBRAD) are recorded at likelihood 0 almost always
- [x] 2.5 Counts per diagnosis, folds 1-9 (`results/02_label_counts_folds1to9.json`)
- [x] 2.6 Chose Uni-G as main measurement source (12SL missing PR on 9.27% of
      folds 1-8; Uni-G's worst column misses 0.37%) — `results/02_measurement_source_missingness.json`
- [x] 2.7 Automated tests: no patient in two folds (0/18,869), fold 10 locked,
      banned-column guard — 7/7 tests passing
- [x] Lead name/order/units/sampling-rate confirmed from a sample wfdb header
      (500 Hz, 12 leads, mV, standard order) — matched by name, not position
- [x] Wave model run on folds 1-8, compared with Uni-G (overall + per diagnosis) —
      resumed after an interrupted first run, completed; see `reports/03_wave_model_vs_ptbxlplus.md`

## Step 3 — Record paper problems
- [x] `reports/01_paper_problems.md` written

## Decision: main classifier changed to pretrained Ribeiro et al. 2020 model
(overrides the ResNet-from-scratch plan below — see `PAPER_NOTES.md`)
- [x] Training-data exclusion of PTB-XL/Chapman CONFIRMED from the paper itself
- [x] Exact version/checksum recorded for model + CODE-test set (both MD5-verified)
- [x] Reproduced published Table 2 on the 827-ECG CODE-test set (within ~0.02-0.03
      F1 per class) — `reports/05_ribeiro_reproduction.md`
- [x] Signal-scale ambiguity resolved empirically: feed HDF5/PTB-XL signal
      unscaled (x1), not x1000 - x1000 collapses the model
- [x] Convert PTB-XL to model input format (resample 400Hz, pad 48/48, lead
      order by name, scale x2.05) - src/neural/ribeiro_convert.py, 12 tests
      passing, 5-ECG visual check - results/06_conversion_check_plot.png
- [x] Run model on PTB-XL folds 1-9 (no retraining), fold 10 locked - 19,601
      records, 0 errors - results/10_ribeiro_predictions_folds1to9.csv
- [x] Best-F1 cut-offs set on folds 1-8 only (1dAVb/RBBB/LBBB) -
      results/11_fold1to8_metrics.json
- [x] RBBB vs PTB-XL CRBBB/IRBBB mapping reported - RBBB output tracks
      complete block specifically (95% CRBBB vs 14% IRBBB flagged)
- [x] Headroom check (PR>=200/QRS>=120 vs model misses and correct negatives)
      - reports/07_ptbxl_folds1to9_results.md, results/12_headroom_check.json

## Re-checks before rules (Parth's follow-up, folds 1-8 only)
- [x] Lead order proven from signals (Einthoven/Goldberger identities) - confirmed correct
- [x] Scale reframed as empirical factor, swept at 1.0/1.5/2.05/3.0/5.0 - kept 2.05
- [x] Error counts (TP/FN/FP/TN) per diagnosis, FP vs measurement cutoff
- [x] Combiner comparison A0/G1/G2/H, patient-safe CV, bootstrap CIs, fixed/broken vs A0
- [x] Label check: 1AVB vs PR over 200ms disagreement (75.2% / 28.9%)
- See reports/08_rerun_checks.md

## Phase 3 - Neural baseline (superseded by the Ribeiro-model decision above;
ResNet1d kept in `src/neural/` for Phase 7's second model, not deleted)
- [ ] Not applicable for the pilot classifier anymore

## Test-plan change before any rule result was seen (Parth's instruction, 2026-12-26)
- [x] Go/no-go changed from the fold-9 pilot to cross-validation on folds 1-8
- [x] Pass mark committed: net interval above zero, fixed:broken >= 2.0,
      macro F1 beats 95/100 shuffled runs - `configs/gate.yaml`
- [x] Fold 9 locked in code same as fold 10 (`Fold9LockedError`,
      `src/data/folds.py`) - final test is folds 9+10 together, scored once,
      each fold also reported separately
- [x] Reason + "G1 already known" disclosure recorded in `PAPER_NOTES.md`

## Phase 4 - Build the rules (folds 1-8 only, fold 9/10 untouched)
- [x] Small decision tree per diagnosis, out-of-fold, depth 1 (1AVB) / <=3
      (CRBBB, CLBBB), min 20 records/leaf - `scripts/19_phase4_rules.py`
- [x] Leaf evidence = add-one-smoothed log-odds; missing measurement -> 0
- [x] Learned cut-offs matched to 79 guideline chunks, compared, not adjusted
- [x] Eight systems (A0/B/C/D/E/F/G/H) compared, all three diagnoses, CLBBB
      kept in every table - `reports/10_phase4_rules.md`
- [x] `rules/rules.md` written in plain English for a cardiologist
- [x] Gate applied to C (main system) on folds 1-8 CV - **PARTIAL**: only
      CRBBB passes all three criteria; 1AVB and CLBBB fail the fixed:broken
      ratio (1AVB also fails the NET-above-zero criterion). Macro F1 beats
      100/100 shuffled runs. G (plain LR on raw measurements) beats C on
      every diagnosis - reported plainly per the PDF's own instruction.
- See `reports/10_phase4_rules.md`, `results/19_phase4_rules.json`

## Redesign - system E, ontology-guided graded evidence (folds 1-8 only)
(Parth's one approved redesign after C failed and G won; `configs/gate_v2.yaml`
committed before running, per PAPER_NOTES.md)
- [x] Design pre-registered before running: measurement sets taken verbatim
      from `kb/ontology/labels.csv`, reference = median of disease-negative
      folds-1-8 records, missing measurement forced to exactly zero evidence
- [x] E vs A0, E vs G, E vs E-wrong, E-shuffled (100 repeats), C kept in
      every table - `scripts/20_system_e.py`
- [x] Gate v2 result: E vs A0 improves on C (2/3 diagnoses pass instead of
      1) but still fails overall (1AVB fails outright; pooled ratio 1.72 <
      2.0). E vs G fails everywhere the pre-committed 0.01 slack is checked
      (E loses to G on AUPRC for all three diagnoses). `overall_pass_vs_A0
      = False`, `overall_pass_vs_G = False`.
- [x] Per the pre-commitment: no third design follows. See
      `reports/11_system_e.md`, `results/20_system_e.json`.

## Result accepted - paper reframed, no third design (2026-12-27)
Parth: PARTIAL (C) and system E's result both accepted. No third rule or
ontology design will be tried. Paper is now a comparison of ways to add ECG
measurements to a neural classifier; C and E stay in every table.
- [x] One unified table, A0/C/E/G/H, folds 1-8, all diagnoses + pooled, same
      joint bootstrap throughout (not three stitched-together intervals) -
      `reports/12_unified_table.md`, `results/21_unified_table.json`. G wins
      everywhere; even G does not clear a pooled 2-to-1 ratio (1.81); C's
      pooled NET crosses zero once computed with a proper joint interval.
- [x] G's exact inputs after the V1/V6 fix stated plainly (19 features:
      logit(neural) + 9 raw measurements, each with its own missing flag)
- [x] Wave-model-vs-Uni-G report finished by diagnosis - all 7 tracked
      diagnoses (added SBRAD, LNGQT) - `reports/03_wave_model_vs_ptbxlplus.md`
- [x] Second classifier (standard 1D ResNet) proposed, not trained - design,
      settings, and GPU time (~3.5-4.5h, benchmarked on this machine's GPU)
      - `reports/13_resnet_proposal.md`. Waiting for Parth's OK to train.
- [x] `final_test_plan.md` drafted, not run - G vs A0 is the main comparison,
      H/C/E secondary; folds 9+10 once, then Chapman frozen; success/failure
      stated in advance.
- [x] `PAPER_NOTES.md` updated with every design tried, including failures,
      in one index table.

Parth approved ResNet training with conditions (patient-safe validation fold,
fixed final-model epoch rule, checkpointed/resumable, one trial epoch first,
no tuning to raise the score). Settings fixed in `configs/resnet.yaml` before
any run (commit before training, per project discipline).
- [x] ResNet training script + signal cache (`scripts/22_build_signal_cache.py`,
      `scripts/23_train_resnet.py`) - rewritten once before any real run for
      reliability (Windows DataLoader multiprocessing crash), not for score.
- [x] ResNet CV training (4 fold-pair splits, then one final folds-1-8 model)
      — complete (`results/23_cv_run.log`, `results/23_resnet_training.json`,
      `results/23_resnet_oof_predictions_folds1to8.csv`). Validation
      confirmed to come only from the training folds: each split's `tr` set
      excludes both the held-out pair and the validation fold, and the
      script's own patient-overlap assertion held for all 4 splits (no
      exception, run completed to "ALL DONE").
- [x] AUROC/AUPRC/F1 beside Ribeiro; A0/C/E/G/H/G-lite(wave model) refit on
      the ResNet's OOF predictions, folds 1-8
      (`scripts/29_resnet_comparison.py`, `results/29_resnet_comparison.json`).
      Bare classifier: ResNet and Ribeiro are close on every diagnosis,
      neither uniformly ahead (1AVB AUROC 0.961 vs 0.964; CRBBB 0.992 vs
      0.996; CLBBB 0.998 vs 0.998). Pooled NET vs the ResNet's own A0: G =
      53 [21, 85] — entirely above zero, same direction as on Ribeiro (150
      [103,196]) — the correction survives a second, independently-trained
      classifier. C = 56 [18, 95], E = 45 [14, 74], H = 40 [7, 75], also
      above zero. **G-lite(wave model), same-tool, on the ResNet = 0
      [−26, 28] — includes zero**, unlike on Ribeiro (79 [41, 119]); no
      single diagnosis clears zero either (1AVB −13 [−30,4], CRBBB 12
      [−1,25], CLBBB 1 [−13,16]). Reported plainly: this correction's effect
      is not confirmed on the ResNet, even though it is on Ribeiro.
- [x] Chapman readiness, folds 1-8 only, Chapman data not touched -
      `scripts/24_chapman_readiness.py` + `scripts/25_same_tool_and_bias.py`,
      `results/24_chapman_readiness.json`, `results/25_same_tool_and_bias.json`.
      Wave model covers 3 of G's 9 inputs (PR, QRS, HR-from-RR; no V1/V6).
      A cross-source swap (fit on Uni-G, score with the wave model) fails
      badly (pooled NET −186); the **same-tool test** (fit and score both
      with the wave model) passes the pre-registered
      `configs/chapman_decision_rule.yaml` pass mark — pooled NET 79
      [41, 119] vs G-lite-on-Uni-G's 56 [14, 99] (intervals overlap, not
      shown to differ), both entirely above zero. **G-lite is used on
      Chapman, UNCHANGED** — fit once on PTB-XL folds 1-8 with the wave
      model's own measurements, no refitting/recalibration on Chapman.
      Root cause of the swap failure: PR's wave-minus-UniG bias flips sign
      between NORM (+19ms) and 1AVB (−19ms); QRS's bias is large but
      stable across diagnoses.
      SBRAD's over-counted beats confirmed by direct plotting (10 records,
      `results/27_overcounted_plots/`) as mostly the wave model flagging a
      T-wave as a second QRS; the proposed "amplitude < 40% of record max"
      quality check was **not approved** (a tall ectopic beat could flag
      normal beats) — wave model unchanged, extra-beat problem reported as
      a limitation: HR disagrees from Uni-G by >20% in 1.92% of folds-1-8
      records overall, up to 7.47% in SBRAD
      (`results/28_hr_disagreement_and_tool_bias.json`). Same file, **wording
      corrected**: Uni-G and 12SL agree closely with each other on QRS
      (within 2ms), and the wave model reads QRS wider than *both* of them
      by a similar amount (+26ms vs Uni-G, +28ms vs 12SL) — the wave model
      is biased against both independent tools, not just against Uni-G.
      ECGDeli disagrees by yet more in the same direction (−37ms) — a
      *separate* disagreement, not evidence that excuses the wave model's
      own bias against Uni-G/12SL. PR: Uni-G/12SL agree closely (+12.4ms,
      +11.8ms), so the wave model's ~12ms PR bias is likewise real against
      both; ECGDeli's ~100ms PR disagreement is most likely its own
      different definition (e.g. PQ segment), not a comment on the wave
      model.
- [x] `final_test_plan.md` revised: main success criterion is now pooled
      NET(G vs A0) 95% interval above zero (G already clears this on folds
      1-8: 150 [103, 196]); the 2-to-1 ratio is stated as the earlier gate's
      mark, not re-imposed; Ribeiro stated as the main classifier, ResNet as
      second; Chapman section states G-lite is used (same-tool test passed)
      and its label mapping to Chapman's SNOMED vocabulary, verified against
      Chapman's own `ConditionNames_SNOMED-CT.csv` (1AVB exact; CRBBB/CLBBB
      map to Chapman's generic RBBB/LBBB, no complete/incomplete split there).
- [x] `PAPER_NOTES.md` updated: training script rewrite, Chapman readiness
      (both tests), bias/spread root cause, SBRAD beat-plotting finding, and
      why H beat G in `reports/09` but not in `reports/12`.

Parth's next instruction (folds 9/10/Chapman still not unlocked):
- [x] Direct comparisons G vs C/E/H, folds 1-8, both classifiers
      (`scripts/30_direct_comparisons.py`, `results/30_direct_comparisons.json`).
      On Ribeiro, G clearly beats C and E (NET/AUPRC-diff intervals both
      above zero); G vs H is tied (crosses zero both ways) - "simple is
      best" holds against C/E, not against H. On the ResNet, none of G vs
      C/E/H clears zero on NET.
- [x] `final_test_plan.md` extended: main test restated plainly (Ribeiro, G
      vs A0, pooled NET, folds 9+10); direct-comparisons table added;
      "Expected precision" section added (grounded in the dress rehearsal's
      own numbers, not a guess); Chapman section states Ribeiro+G-lite is
      the main external test, ResNet+G-lite also reported with no gain
      expected (folds-1-8 result already crosses zero); "what counts as a
      real bug after the freeze" section added, with the before/after-fix
      dual-reporting rule.
- [x] Dress rehearsal: `scripts/31_final_test.py --mode rehearsal` runs the
      exact final-test script, folds 1-6 fit / 7,8 pretend-test (inside the
      already-unlocked range). Checked row counts, zero patient overlap,
      label counts, missingness, threshold sanity, output tables - all
      correct (`results/31_final_test_rehearsal.json`). Labeled a software
      test throughout, not a result.
- [x] Freeze package written in `final_test_plan.md`: commit, both model
      sha256 checksums, G/G-lite's exact inputs, pinned package versions,
      the one real-run command. **Three real gaps found and flagged, not
      hidden**: Ribeiro has no fold-10 predictions yet (small known script
      edit, not done), the ResNet has no folds-9/10 predictions at all (new
      inference script, not written), and H's "modal of 8 runs" freezing
      rule can't be followed because those runs' hyperparameters were never
      saved (a stand-in is used in the rehearsal, needs Parth's OK before
      real use). `frozen-v1` tag **not created** - waiting for GO.

Parth's 8-item fix list on the freeze package (2026-12-27, folds 9/10/Chapman
still not unlocked, `frozen-v1` still not created):
- [x] `scripts/31_final_test.py` split into `freeze` (folds 1-8 only, saves
      checksummed `manifest.json` + joblib artifacts) and `score` (verifies
      checksums, refuses on fold/patient overlap, fits nothing) - this is
      what lets the freeze be committed and tagged `frozen-v1` before folds
      9/10 are unlocked, not after Chapman as before.
- [x] H's hyperparameters: "modal of 8 runs" rule retired (never actually
      recordable), replaced by one `GridSearchCV` at freeze time, recorded
      in `manifest.json`'s `H_best_params`/`H_hyperparameter_note`.
- [x] Three missing scripts written, each reproduction-tested on
      already-unlocked folds before being trusted:
      `scripts/32_predict_ribeiro_folds.py` (max|diff| 5e-7, 50 records),
      `scripts/33_predict_resnet_folds.py` (max|diff| 3.1e-5 to 6.4e-5
      across the 4 CV checkpoints on their own held-out folds; also
      confirms from `scripts/23_train_resnet.py`'s code that the final
      model's `val_idx=None` run used fold 9/10 for nothing, including
      stopping), `scripts/34_predict_wave_model_folds.py` (max|diff| 0.0,
      20 records).
- [x] Dress rehearsal rerun with the freeze/score split - numbers
      unchanged (pooled Ribeiro G NET 31 [6, 54], ResNet 12 [−5, 28]) -
      `results/31_final_test_score_rehearsal_f1to6.json`.
- [x] Chapman section rewritten: NeuroKit2 removed (wave model is already
      the tool); success/partial/failure criteria added, mirroring folds
      9/10; record exclusions restated as none-needed (disjoint datasets),
      decided from the label file for ground truth only; LBBB-may-include-
      fascicular-block caveat stated; bootstrap restated as record-level
      (no patient-ID field in Chapman's header, confirmed against a real
      downloaded header); unit/lead-order/resampling written up against
      that same real header (no resampling, no lead reordering needed;
      flags a real contradiction in the PhysioNet page's own prose); the
      5-record file-reading test reported as **blocked** - no Chapman data
      on this machine yet.
- [x] Bug rule changed: after folds 9/10 are unlocked, any bug is now
      stop-and-tell-Parth-first, not auto-fix-and-redo.
- [x] Example-record selection now via `select_examples()`, fixed seed 42,
      without-replacement, capped at 10 - not picked by hand.
- [x] Three wording fixes: removed the pre-written "C again underperforms
      G" example; added that C (56) and G (53) are statistically similar
      on the ResNet, restricting "rules worse than raw measurements" to
      Ribeiro only; corrected ECGDeli's QRS-bias direction (opposite, not
      "same direction/more of the same" as an earlier entry had it -
      correction logged in `PAPER_NOTES.md`, append-only).
- `frozen-v1` tag still **not created**; folds 9, 10 and Chapman still
  locked - nothing scored.
- [x] Chapman 5-record file-reading test run and passed
      (`scripts/35_chapman_file_read_test.py`) - the 4,447-record Phase 0
      inventory was found at `ECGenius-Ontology-CDSS/data/raw/physionet_test_set`
      (read-only source); 5 records (fixed seed 42) copied into
      `data/raw/chapman_sample/` and read with `wfdb`. All pass: fs 500,
      5000 samples, PTB-XL's own lead order, mV units, gain 1000/baseline
      0, fs already == the wave model's `TRAINED_FS`. No `#Dx`, no
      measurement, no classifier run - file reading only.

Professor's review, 6 items, folds 1-8 only, no method changes/freeze/
tag/unlock (2026-12-27):
- [x] Diagnosis-wise tables (sensitivity/specificity/precision/F1/AUPRC/
      fixed/broken/net/macro-F1, change-from-A0 CIs) + "possible harm"
      flag, both classifiers (`scripts/36_diagnosis_wise_report.py`,
      `results/36_diagnosis_wise_report.json`); same fields added to
      `scripts/31_final_test.py`'s `score` step, numbers unchanged.
- [x] Measurement agreement: bias/limits-of-agreement/Bland-Altman/
      proportional-bias/missing-rate for PR,QRS,HR vs Uni-G and 12SL, plus
      two impact checks (`scripts/37_measurement_agreement.py`,
      `results/37_measurement_agreement.json`, plots in
      `results/37_bland_altman/`). Wave model not corrected/retrained.
- [x] Cardiologist review pack: 70 anonymized 12-lead images, shuffled,
      blank answer form, separate answer key
      (`scripts/38_cardiologist_review_pack.py`,
      `results/38_cardiologist_review/`). 70% PTB-XL human-validated.
- [x] Patient separation re-proven directly (0/45 fold pairs share a
      patient) and bootstrap/effect-size statistics added
      (`scripts/39_patient_separation_check.py`,
      `scripts/40_effect_sizes.py`); bootstrap's no-retraining-variation
      caveat and "several secondary comparisons" wording added to
      `final_test_plan.md`.
- [x] Label rule written into `final_test_plan.md`: main test scores
      PTB-XL labels only, cardiologist pack never changes a label/cutoff/
      method.
- [x] Freeze list gap closed: `input_checksums` (weights, preprocessing,
      measurement-extraction inputs, evaluation code) added to
      `manifest.json` at freeze time; rehearsal confirms no number changed.

Professor's second review, 6 more items, 2026-12-27 (approved with fixes,
ending in the real freeze):
- [x] Units bug fixed: pooled net was mislabeled "per 1,000 ECGs" when it
      was per 1,000 ECG-diagnosis decisions; `scripts/40_effect_sizes.py`
      now reports both, correctly labeled (pooled G Ribeiro: 8.61 per
      1,000 ECGs [5.91, 11.25]).
- [x] Equal-sensitivity secondary analysis added to
      `scripts/31_final_test.py` (freeze + score): a second threshold for
      G matching A0's sensitivity, reported separately, never touching
      the main test.
- [x] RBBB (CRBBB) trade-off written as counts, full ResNet table, in
      `final_test_plan.md` (`scripts/36_diagnosis_wise_report.py` now
      exposes the four fixed/broken sub-counts).
- [x] Limitations section added to `final_test_plan.md` (QRS-bias
      crossing rate, net falling at high wave/Uni-G disagreement).
- [x] All tests re-run (17/17 passed); final freeze + score rehearsal
      re-run on folds 1-6/7-8, byte-identical to the prior rehearsal.
- [x] Real freeze, folds 1-8, tag `frozen-v1` — see below.
- [x] (Mid-task) `Answer_sheet.xlsx` built to replace the unclear
      `answer_form.csv`, same 70 ECGs/order, verified clean of leaks.

Part A, two gaps closed in `frozen-v1`, 2026-12-27 (`frozen-v1` not
moved or deleted; `frozen-v1.1` carried forward):
- [x] ResNet + G-lite(wave) cut-off fitted and saved (was missing -
      `load_fit_frame()` loaded wave-model measurements for Ribeiro
      only; fixed).
- [x] Checksums added for the wave model's own weights
      (`resunet_ludb_best.pt`), the ResNet preprocessing
      (`scripts/22_build_signal_cache.py`), and `scripts/32/33/34`.
- [x] Confirmed every pre-existing threshold unchanged (direct diff,
      `frozen-v1` vs `frozen-v1.1`) - byte-identical.
- [x] All tests re-run (17/17) and freeze+score rehearsal re-run on
      folds 1-6/7-8 - byte-identical to the prior rehearsal.
- [x] Real freeze, folds 1-8, tag `frozen-v1.1`.

## Later phases
- [ ] Phase 5/final test (plan drafted in `final_test_plan.md`;
      `frozen-v1.1` now exists and is tagged - scoring on folds
      9/10/Chapman still waits on Parth's explicit unlock), Phase 6+ —
      not started

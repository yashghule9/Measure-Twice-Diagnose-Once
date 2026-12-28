# METHODS_CHECK.md

For every method description in `main.tex`, the exact file and line (or JSON
key path) of the code that was opened and read to verify it, before writing
or correcting the claim. All files below are in the read-only experiment
repo `Measure-Twice-Diagnose-Once` (and, where marked, its read-only sibling
`ecgenius-specialist-experts/ecgenius-wp5`), opened directly, not recalled
from memory or from a prior report.

## 1. Ribeiro classifier: lead handling, input shape, scale factor

**File read in full:** `src/neural/ribeiro_convert.py` (46 lines).

- `RIBEIRO_LEAD_ORDER = ["DI","DII","DIII","AVL","AVF","AVR","V1",...,"V6"]`
  — 12 leads, confirming the model takes all 12 PTB-XL leads directly.
- `PTBXL_TO_RIBEIRO_PERM = [0,1,2,4,5,3,6,7,8,9,10,11]` — a **reorder**
  (permutation) of the 12 already-present leads, not a reconstruction of
  missing ones.
- No Einthoven/Goldberger identity, no limb-lead derivation anywhere in
  this file.
- `resample_poly(up=4, down=5)` → 500 Hz to 400 Hz; zero-pad 4,000→4,096
  samples (48 each side, confirmed by direct read of the padding logic).
- `RIBEIRO_SCALE_FACTOR = 2.05`.

**Correction made:** the draft's earlier claim that 4 limb leads were
"reconstructed from the Einthoven and Goldberger identities" was wrong. The
likely source of that confusion: `scripts/13_lead_order_check.py` uses
those same identities, but only to **verify** channel order against the
raw signal (`reports/08_rerun_checks.md`, Sec. 1) — a check, not a
reconstruction step in the conversion pipeline itself.

## 2. Measurements: G_COLS, GLITE_COLS, ONTOLOGY_FEATURES

**File read:** `scripts/31_final_test.py`, lines ~130–170.

```
G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
          "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1",
          "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]        # 9 total, no QT
GLITE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]  # 3
ONTOLOGY_FEATURES = {
  "1AVB":  ["PR_Int_Global"],
  "CRBBB": ["QRS_Dur_Global", "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "S_Amp_V6"],
  "CLBBB": ["QRS_Dur_Global", "R_Amp_V1", "R_Amp_V6"],
}
```

**Correction made:** draft previously said "nine measurements ... PR
interval, QRS duration, QT interval, heart rate, and five further" — wrong;
QT is not in `G_COLS` anywhere. Fixed to PR, QRS, HR + six V1/V6 amplitudes.

## 3. Ontology combiner (E): continuous, not discretized, evidence

**File read:** `scripts/31_final_test.py`, `build_reference_values` /
`build_E_matrix`, lines ~246–256.

```
value = (raw_value - reference_median_of_this_diagnosis_negatives) * (1 - missing_flag)
```

This is a continuous, reference-centered deviation per ontology-linked
column — confirmed directly from the function body. **Correction made:**
the draft's earlier claim that E converts measurements to "graded evidence
(normal / borderline / abnormal)" was wrong; fixed to the continuous
description above.

## 4. Rules (C) and gradient boosting (H)

**File read:** `scripts/31_final_test.py`: `leaf_evidence_table` /
`tree_evidence_apply` (system C: one hand-written decision tree per
diagnosis + a 2-feature logistic regression on score + the single most
diagnostic measurement); `build_matrix` (feeds G, H and G-lite identically,
confirming H uses the same 9-column input as Measurements, just a
gradient-boosted-tree model instead of logistic regression).

## 5. Systems D and F: real but not shown / not a peer system

- **D** (null control: C's structure with measurement inputs replaced by
  independent noise): described once in `PAPER_NOTES.md` line ~301
  ("Behaves like noise, as a null should (`reports/10`)"). Grepped every
  `numbers.tex` macro and every table in the draft: **no macro or table
  cell anywhere references D's result.** Per the instruction ("drop them
  if their results are not shown"), D is **dropped** from
  Table~\ref{tab:methods} and from the methods-compared prose entirely.
- **F** (a single flat clinical cut-off, e.g. PR>200ms for 1AVB): real,
  `scripts/12_headroom_check.py` / `results/12_headroom_check.json` /
  `reports/07_ptbxl_folds1to9_results.md`. Its own result (the
  false-alarm-per-recovered-case ratios) **is** shown, in prose, in
  Development Results. It was never fit/scored as a lettered peer system
  with its own pass mark alongside A0/C/E/G/H — so it keeps its prose
  result but loses the letter "F" and its row in the methods table,
  per the instruction's own distinction between "checked during
  development as a motivation check" and "a peer method."

## 6. Matched cut-offs: sensitivity, not specificity

**File read:** `scripts/31_final_test.py`, `threshold_for_target_sensitivity`;
`scripts/48_chapman_score.py`, `glite_equal_sens_threshold`. Both functions
solve for the operating point that reproduces Neural-only's own
**sensitivity**, measured on development/fit-fold data. The draft's three
occurrences of "matched to A0's specificity" were wrong and are corrected
to "sensitivity" throughout (cut-offs subsection, Main Test Results,
Chapman section).

## 7. False-alarm / cases-lost sign convention

**File/field read:** `results/43_folds910_report_stats.json`,
`equal_sensitivity_pooled.false_alarms_removed_vs_A0_point` and
`.real_cases_lost_vs_A0_point`; same field names in
`results/48_chapman_score.json`. Confirmed by direct read:
`false_alarms_removed` is **positive when alarms fall**; `real_cases_lost`
is **positive when more cases are lost** (negative = more caught). Exact
values matched the correction list exactly: final test Ribeiro
`false_alarms_removed=24`, `real_cases_lost=-12` (12 more caught); Chapman
Ribeiro `false_alarms_removed=-87` (87 more alarms), `real_cases_lost=133`
(133 more missed); Chapman ResNet `false_alarms_removed=169`,
`real_cases_lost=45`. The stored macro **values** in `numbers.tex` were
already numerically correct before this pass; only the surrounding
**prose verbs** in `main.tex` had the sign backwards in four places, all
now fixed.

## 8. The 2.05 scale factor: real sweep and real reasoning

**File read:** `reports/08_rerun_checks.md`, Sec. 2 (full 5-point sweep
table: factors 1.0, 1.5, 2.05, 3.0, 5.0, with per-diagnosis AUPRC and mean
AUROC/AUPRC for each); `PAPER_NOTES.md` lines ~125–140 (decision
rationale). Confirmed: 1.5 beats 2.05 very slightly on both mean AUROC
(0.9855 vs 0.9853) and mean AUPRC (0.8098 vs 0.8069); 2.05 was kept because
it was derived independently (amplitude-matching) **before** any PTB-XL
label was consulted, and switching to whichever factor scores highest
against the very labels being evaluated would be tuning to win. The
draft's old 3-point {1.0, 2.05, 10.0} sweep description and the word
"correct" (for 2.05) are both replaced.

## 9. The folds-9/10 scoring bug

**File/text read:** `PAPER_NOTES.md` lines ~955–984. The real description:
`load_fit_frame()` hardcoded references to the folds-1–8(-9)
training/rehearsal prediction files (`RIBEIRO_CSV`, `RESNET_CSV`,
`WAVE_CSV`) regardless of which folds were actually requested — for a
folds-9/10 request this would have silently scored against files that do
not cover folds 9/10 at all. Caught while preparing to score, **after**
folds 9/10 were unlocked but **before** any score was computed; fixed,
disclosed, re-checked (seven specific checks), re-tagged `frozen-v1.2`,
re-verified by checksum. The draft's wording is now aligned to this exact
sequence rather than a vaguer "routed to the wrong fold" paraphrase.

## 10. Chapman subset-to-full-set switch

**File/text read:** `PAPER_NOTES.md` lines ~1096–1112. The real numbers:
initial subset 4,447 records (its own internal selection criteria
unverifiable from this project or its read-only source); switched, before
any Chapman score was computed, to the full PhysioNet `ecg-arrhythmia`
1.0.0 release (45,152 records), tag `chapman-ready-v2`. **This is now
stated in the Data and folds subsection**, where it was previously
missing entirely. Note a bug introduced and then caught in this same
drafting pass: an early version of this sentence wrote `\NChapmanFull`
(45,152, the full release) where it should have said the 4,447-record
subset size — caught by cross-checking the macro's own definition against
the sentence using it, fixed by adding a dedicated `\NChapmanSubset{4,447}`
macro.

## 11. Dagger marks (NET entirely below zero)

**Computation:** every one of the 30 per-diagnosis NET 95% CI cells in the
final-test table (Table II) was checked against "CI upper bound < 0."
**Zero cells qualify.** The draft's previous two daggers (ResNet-Ontology/
CLBBB, CI [-12,3]; ResNet-Meas-3/CLBBB, CI [-11,8]) were both wrong — both
CIs cross zero. Table II now carries no daggers in the final-test table;
Table III (Chapman) keeps its two daggers (Ribeiro 1AVB, CI [-192,-114];
ResNet CLBBB, CI [-91,-53]), both independently re-verified as entirely
below zero.

## 12. CLBBB-only-positive-individually / CRBBB sensitivity loss

**Field read:** `results/31_final_test_score_frozen-v1.2.json`,
`<classifier>.per_diagnosis.<diag>.<method>.net_95ci` and
`.sensitivity_change_vs_A0` / `.sensitivity_change_95ci`. Ribeiro
Measurements per-diagnosis NET CIs: 1AVB [-4,30] (crosses zero), CRBBB
[-7,13] (crosses), CLBBB [1,17] (entirely above zero) — confirming CLBBB is
the only diagnosis individually positive for Measurements on the pretrained
classifier. CRBBB sensitivity-change values for all 5 non-baseline methods,
both classifiers, read directly and reported in the new
`\SensCRBBB*` macros and in Main Test Results prose.

## 13. Wave-delineation model validation (LUDB, QTDB, ResUNet, bias)

**Files read (read-only, `ecgenius-specialist-experts/ecgenius-wp5/results/`,
a checked-reusable asset per this project's own rules, not code written for
this paper):**
- `measurement_validation_ludb.json` — PR/QRS/QT MAE and median vs LUDB's
  own cardiologist ground truth, n=30.
- `measurement_validation_qtdb.json` — same pipeline, no refit, applied to
  QTDB, n=105 (a true external-set check).
- `resunet_ludb.json` — underlying beat-boundary detector's sensitivity and
  onset/peak/offset MAE for P, QRS, T on LUDB.
- Bias vs Uni-G/12SL (QRS +26.3 ms / +28 ms; PR +12.4 ms / +11.8 ms) and
  per-diagnosis QRS bias (1AVB +28.1, CRBBB +27.1, CLBBB +37.6): read from
  `reports/03_wave_model_vs_ptbxlplus.md` (full file) and `PROGRESS.md`
  lines ~150–201 (the explicit "+26ms vs Uni-G, +28ms vs 12SL" sentence).
- Over-counted-beats/SBRAD HR disagreement (1.92% overall, 7.47% in SBRAD):
  `results/28_hr_disagreement_and_tool_bias.json`, cross-checked against
  `PROGRESS.md`'s narrative description of the same numbers.

## 14. PR interval vs 1AVB label disagreement

**File read:** `reports/08_rerun_checks.md`, lines ~125–140 (exact table:
1,815 folds-1–8 records with PR>200ms; 1,364 (75.2%) not labelled 1AVB; of
634 labelled 1AVB, 183 (28.9%) have PR≤200ms). Added to Limitations, not
previously in the draft.

## 15. PTB-XL cardiologist-review human-validation flag

**File read:** `scripts/38_cardiologist_review_pack.py`, line ~189:
`validated = bool(meta8.loc[ecg_id, "validated_by_human"])`. Confirms the
real PTB-XL column name is `validated_by_human` (a per-record boolean flag
from PTB-XL's own annotation process), not "PTB-XL's own underlying
clinical labels" as the draft previously, vaguely, said.

## 16. Related Work: HRNN and the knowledge-fused network

Re-verified against the actual papers (not from memory), via a live fetch
of the knowledge-fused network's full PMC text and a web search summary of
the HRNN abstract/arXiv listing:
- **HRNN** (Bian et al., arXiv:2206.10592): a separate rule-inference
  module is fused with the convolutional classifier's prediction through a
  super-learner treating both as meta-learners — confirmed from the
  paper's own description, replacing the draft's vaguer "adds clinician
  rules ... as additional network inputs."
- **Knowledge-fused network** (Jin et al., PMC10901870 /
  10.1038/s43856-024-00464-4): confirmed a "Medical Post-processing
  Module" that corrects sinus bradycardia (SB) and sinus tachycardia (ST)
  predictions using RR-interval/rhythm criteria, and confirmed the paper
  validates against three external public datasets (MIT-BIH, CODE,
  PTB-XL) "to verify generalization," though with numeric results reported
  only in supplementary material (not independently fetched/confirmed —
  see "Not confirmed" list below). The draft's blanket "none of them
  tests [transfer]" claim was removed, since this is no longer accurate for
  the knowledge-fused network's own generalization check (even though it
  still does not test transfer of a **fitted combiner** across classifiers,
  which remains this paper's distinct contribution).

## 17. New references: LUDB, QTDB, Wide & Deep, OntoDiagnose

- **LUDB**: Kalyakulina et al., *IEEE Access*, vol. 8, pp. 186181–186190,
  2020, DOI 10.1109/ACCESS.2020.3029211 — confirmed via the paper's own
  IEEE Access and PhysioNet pages.
- **QTDB**: Laguna, Mark, Goldberger, Moody, *Computers in Cardiology*,
  vol. 24, pp. 673–676, 1997 — confirmed via PhysioNet's own citation
  page for the dataset.
- **Wide & Deep**: Cheng et al., DLRS@RecSys 2016 workshop, ACM, DOI
  10.1145/2988450.2988454 — confirmed via DBLP and the ACM DOI.
- **OntoDiagnose**: searched again (two further targeted queries this
  pass); no paper, tool or project under this exact name was found. Left
  out, as before, rather than guessing which of several unrelated
  ECG-ontology papers (UFES's "ECG Domain Ontology," a 2015 IEEE JBHI
  ECG-ontology-plus-diagnosis-rules paper, a 2021 Springer ontology-driven
  arrhythmia paper) it might refer to.

---

## Items in this paper that could NOT be confirmed against code or a results file

1. **OntoDiagnose** — no matching source found (see item 17); left out of
   `references.bib` and Related Work, as in the prior pass.
2. **The knowledge-fused network's actual MIT-BIH/CODE/PTB-XL numeric
   results** — the paper states it checked generalization against these
   three datasets, but the specific numbers are in a Supplementary
   Discussion / Supplementary Tables 2–5 that were not fetched or read.
   The draft's Related Work sentence is worded to reflect only what the
   main text itself states ("checks generalization... though with detailed
   results reported only in supplementary material"), not any numeric
   claim from that supplement.
3. **The HRNN post-processing/rule-module's exact internal algorithm** —
   confirmed only at the level of "a rule-inference module fused via a
   super-learner," from the paper's own abstract/description; the specific
   rules themselves were not read from the paper's full text or its linked
   code (github.com/alwaysbyx/ecg_processing).
4. **Balance.sty's provenance** — `ecg-paper/` carries a local
   `balance.sty`/`cinc.cls`/`cinc.bst`/`template.tex` left over from an
   earlier, now-abandoned CinC-template attempt; the current IEEE build
   compiles successfully regardless of whether LaTeX resolves `balance.sty`
   from this local copy or from the MiKTeX system installation, and this
   was not specifically disambiguated (harmless either way, since the
   content is standard and unmodified).

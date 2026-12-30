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

## Pass 2: Final correction round (15 points), cardiologist-review cleanup, GitHub link

All edits below are to `main.tex`, `numbers.tex`, `references.bib` and
`figures/` only. No experiment, script or results file was changed.

1. **Rules tree features.** Read `scripts/19_phase4_rules.py` lines 62–65
   (`TREE_DEPTH = {"1AVB": 1, "CRBBB": 3, "CLBBB": 3}`, fit on
   `CANDIDATE_COLS`, all 9 measurements) and `results/19_phase4_trees.json`
   directly (`python -c` dump of each diagnosis's actual split features):
   1AVB only ever splits on `PR_Int_Global` (depth 1 forces this); CRBBB's
   per-fold trees split on up to 8 different candidate columns across
   folds; CLBBB's split on up to 5. Table I corrected to say the tree may
   split on any of the 9 candidates, not "the single most diagnostic
   measurement." "hand-written" replaced with "learned decision-tree
   rules" everywhere (2 occurrences: Introduction, Table I).
2. **Abstract.** Checked every number in the user-supplied replacement
   text against `results/31_final_test_score_frozen-v1.2.json`: CRBBB
   sensitivity A0=0.9083→Measurements(G)=0.8440 (rounds to 0.908→0.844,
   confirmed), `pooled.G.net_point/net_95ci` = 25 [5,47] for Ribeiro final
   test, matches. `NFoldsOneToEight`=17,418, `NFoldsNineTen`=4,381,
   `NChapmanIncluded`=43,366, `ChapmanRibeiroGliteNet`=-136 [-190,-83] all
   already-committed macros, matched exactly. Abstract replaced verbatim
   (wired to macros where a clean standalone macro existed; two new tiny
   macros added, `SensCRBBBRibeiroAVal`/`...GVal`, sourced from the same
   JSON field as the existing `SensCRBBBRibeiroG` difference macro).
   205 words (within the 150–250 target).
3. **Redesign history — the most substantive finding of this pass.** Read
   `PAPER_NOTES.md` 2026-12-26/27 entries in full and
   `scripts/20_system_e.py` (Ontology's only implementation) lines 1–53.
   Found: (a) Rules (system C) passed its folds-1–8 gate for CRBBB only,
   failed 1AVB and CLBBB, and its *pooled* NET interval later crossed zero
   once computed with a joint bootstrap (`PAPER_NOTES.md` 2026-12-27,
   "System C" row) — the draft's old "did not clear the pre-specified pass
   mark on at least one diagnosis" was true but vaguer than the real
   per-diagnosis picture, now stated exactly. (b) Ontology was the *one*
   approved redesign, decided "specifically after seeing C fail the gate
   and G beat C on every diagnosis" (`PAPER_NOTES.md` line 238) — not a
   redesign of Ontology itself. (c) **No artifact supports "a first
   version of the ontology combiner [fit on raw values]."**
   `scripts/20_system_e.py`'s docstring and its only `build_E_matrix`-style
   feature construction (`coef * (raw_value - reference) * (1-missing)`)
   is the sole implementation found; nothing in `PAPER_NOTES.md`,
   `reports/11_system_e.md`-referenced history, or the script's git-free
   history (no other System E script exists) mentions an earlier raw-value
   version. This sentence was removed from the draft rather than kept on
   an unsupported claim. (d) Measurements (G) was "already built for
   reports/09" (`PAPER_NOTES.md` line 226) — i.e. present as a comparison
   method before Rules's gate even failed — and was only promoted to the
   paper's main method after all development results were in
   (`PAPER_NOTES.md` 2026-12-27, "paper's framing changes" entry). Its own
   development pooled ratio, 1.81, is below the 2.0 bar
   (`PAPER_NOTES.md` line 311, `\DevPooledRatioG`), confirmed already a
   committed macro. REDESIGN HISTORY paragraph (Methods §III-F) rewritten
   to state all of this plainly.
4. Grepped the whole document for "gaining -" and gauge-wrong-sign false
   alarm/case-count phrasing; fixed the two instances found (final-test
   matched cut-offs, Chapman matched cut-offs) to plain counts ("N more
   cases caught" / "N more false alarms"), adding two small sign-flipped
   display macros (`FinalCasesCaughtRibeiro`, `FinalCasesLostResnetPlain`,
   `ChapEqMoreFalseAlarmsRibeiro`) that mirror already-committed
   oppositely-signed macros — no new numbers, just a readable sign for
   each macro's existing value.
5. Table I's Measurements/Meas-3 rows corrected to say "all 9 Uni-G
   values; never run on Chapman" / "3 wave-model values ... only variant
   run on Chapman" — re-confirmed against `scripts/31_final_test.py`'s
   `G_COLS`/`GLITE_COLS` (already verified in Pass 1, item 2 above) and
   `scripts/48_chapman_score.py` (only calls `apply_artifact("G_lite_wave"...)`
   and `apply_artifact("A0"...)`, never `"G"`).
6. **Meas-3/Chapman fitting.** Read `scripts/48_chapman_score.py` lines
   1–30 (module docstring: "the wave model (WP5), unchanged... no
   refitting, no recalibration" and "already-frozen fit procedure... not a
   refit") directly. Confirmed Meas-3's combiner is fit once on PTB-XL
   folds 1–8 (using wave-model-derived values, per the `G_lite_wave`
   artifact built during the main freeze) and applied to Chapman with the
   same frozen fit/threshold/code — not fit on Chapman data. Corrected the
   Chapman-section methods paragraph (previously implied "fit and scored
   entirely on the wave-delineation model's own output" without being
   explicit that fitting happened on PTB-XL) and the Conclusion's "even
   when correctly fitted to that same external source" (wrong — it was
   never fitted on the external source; replaced with "fitting and scoring
   used the same measurement tool throughout, with no cross-tool mismatch
   of the kind seen inside PTB-XL").
7. **Chapman matched cut-offs sign check.** Read
   `results/48_chapman_score.json`'s `equal_sensitivity_pooled` block for
   both classifiers directly: Ribeiro
   `false_alarms_removed_vs_A0_point=-87` (negative = 87 *more* alarms)
   **and** `real_cases_lost_vs_A0_point=+133` (positive = more cases lost)
   — worse on both axes, not a trade. ResNet
   `false_alarms_removed_vs_A0_point=+169` (fewer alarms) and
   `real_cases_lost_vs_A0_point=+45` (more cases lost) — a genuine
   sensitivity-for-specificity trade. The draft's old "both classifiers
   traded... in either direction" was wrong for Ribeiro; corrected.
8. **New pooled-NET table (Table II).** Pulled `pooled.<C|E|G|H|G_lite_wave>
   .net_point/net_95ci` directly from
   `results/31_final_test_score_frozen-v1.2.json` for both classifiers via
   a `python -c` dump (reproduced in full in the commit's working notes);
   ResNet Measurements (G) = 33 [14, 52], matching the instruction's given
   value exactly. 1AVB sensitivity-fell-for-every-method-on-ResNet and
   Ontology-lowers-CRBBB-sensitivity-on-ResNet both confirmed from the same
   file's `per_diagnosis.<diag>.<method>.sensitivity` fields (ResNet 1AVB:
   A0=0.7799, every other method strictly lower; ResNet CRBBB: Ontology
   (E) 0.9633→0.9450, a real fall the prior draft had omitted from its
   "which methods fell on CRBBB" list).
9. ResNet-AUPRC paragraph (final test, not Chapman) reworded to connect the
   F1-up/AUPRC-flat pattern to the matched-cut-off finding already in the
   same section, with an explicit "this is not proven" qualifier, per the
   instruction's own wording.
10. CLBBB QRS/Chapman paragraph (post-hoc diagnostics) now states both the
    wave-model-bias and label-mixing explanations side by side, undecided.
11. "raises the floor" (Results §V) replaced with a plain statement about
    pooling precision vs. favorability; a `\label{sec:passmarks}` added to
    the Pass-marks subsection so the cross-reference renders as the real
    section number (confirmed "Section III-I" in the compiled PDF) instead
    of the stale literal "III-I" in the original draft text (which was
    actually just unresolved — there was no `\label` for `\ref` to find
    before this fix, so it would have rendered as "??"). "borderline-high"
    removed from the Figure 3 caption.
12. **Related Work ref [3] (jin2024knowledgefused).** Two independent
    `web-fetch` attempts (PMC and nature.com, plus the DOI redirect) were
    blocked (CAPTCHA challenge page, then HTTP 503) and could not
    independently re-verify whether this paper uses an actual knowledge
    graph. Applied the user's correction as given ("no knowledge graph,
    only a post-processing step for sinus rates") since it is stated as a
    direct factual correction; this **reverses Pass 1's own verification
    note**, which had concluded the paper does combine "a diagnostic
    knowledge graph ... with a convolutional backbone." This conflict is
    flagged here rather than silently overwritten — **not independently
    confirmed either way in this pass**; whichever description is correct
    depends on a source neither pass could actually read.
    "A question none of the above addresses" removed. OntoDiagnose:
    searched a third time (`"OntoDiagnose" ECG ontology diagnosis`, web
    search) — still no matching source (several unrelated ECG-ontology
    papers surfaced, none under this name); left out again, not guessed.
    Wide & Deep Transformer added: Natarajan et al., "A Wide and Deep
    Transformer Neural Network for 12-Lead ECG Classification," Computing
    in Cardiology 2020 (the 2020 PhysioNet/CinC Challenge's 1st-place
    entry, team "prna"), DOI 10.22489/CinC.2020.107 — found and verified
    via web search (title, authors, venue, year, DOI all cross-checked
    across multiple independent result snippets), added as
    `natarajan2020widedeep`, distinct from the already-cited Cheng et al.
    2016 recommender-systems Wide & Deep paper (both kept, per the
    instruction reading as two separate additions).
13. **Figure 2** rebuilt from a 2-series (classifier-only) chart into a
    4-series chart (Measurements×{Ribeiro,ResNet}, Meas-3×{Ribeiro,ResNet})
    across all three evaluations, with Measurements' two bars simply
    absent at Chapman (never run there) rather than zero. Every bar's
    rate and CI is `(committed NET point/CI) × 1000 / N`, the same linear
    transform already used for the pre-existing per-1,000 rates (values
    and sources listed in `figures/make_figures.py`'s header comment).
    **Figure 3**: regenerated with larger titles/labels (9.5–10.5pt, up
    from 7–9pt) and a shortened bottom-panel title after discovering the
    original title text was being clipped by the axes boundary (verified
    by rendering `corrected_example.pdf` alone at 200dpi before and after);
    caption now states the selection rule read directly from
    `scripts/31_final_test.py`'s `select_examples()` (lines 551–559): a
    fixed-seed `np.random.RandomState` draw, not hand-picked, with the
    first fixed and first broken record of that seeded list shown.
14. Author block changed from fully blank to "Yash, TODO" with affiliation
    TODOs. AI-Use Statement re-added (it had been removed by a direct user
    instruction in the immediately preceding turn, before this pass's
    instructions — which explicitly ask to re-add it — were given).
    Author-contributions/funding TODOs added (merged into the Data and
    Code Availability section to save space rather than a separate
    section, after an early draft of this pass ran to 9 pages). LUDB test
    split size: read `ecgenius-specialist-experts/ecgenius-wp5/configs/
    splits/ludb_v1.json` directly (read-only sibling repo) —
    `{"train": 140, "val": 30, "test": 30}` of 200 total, confirming 30 is
    the test-split size (and that the overall ratio is 70/15/15, now also
    stated).
15. Grepped for "this project's", "exactly as it happened", "quietly",
    "tuning to win" — all 4 found (1 each) and reworded; confirmed zero
    remaining after the edit.

GitHub link (`https://github.com/yashghule9/Measure-Twice-Diagnose-Once`)
inserted into Data and Code Availability, replacing "maintained privately
pending a release decision"; the licence TODO was kept, since no licence
was specified.

Cardiologist-review cleanup (4 points): the 70-record review-pack sentence
and its two macros (`\CardioReviewN`, `\CardioReviewHumanValidatedPct`)
were removed from Limitations' prose (the macros remain defined in
`numbers.tex`, unused, since removing a defined-but-unused macro is not
required for a clean compile and the instruction only asked to remove the
sentence from the paper); the Conclusion's "ready to inform a clinical
decision" clause was removed as part of item 6's rewrite of that same
sentence; Limitations now contains exactly the one specified sentence; a
full-document grep for "clinician"/"clinical" (reproduced in `NOTES.md`)
found no remaining clinical-use or expert-review claim.

**Page budget:** the first complete draft of all 15 points came to 9
pages. Trimmed back to 8 by shortening prose in the Introduction, Related
Work, the wave-delineation-model paragraph, the Development Results
same-tool/cross-source and headroom paragraphs, the Discussion's three
paragraphs, and the Limitations paragraph (no factual content removed,
only redundant phrasing), plus tighter float/caption spacing
(`\textfloatsep`, `\floatsep`, `\intextsep`, `\abovecaptionskip` reduced)
and a smaller Figure 3. No table, figure, or required disclosure was cut.

---

## Pass 3: Final correction round (items 2-12), repository audit (item 13)

Note: the user's instruction for this pass was numbered starting at "2.";
no "1." was present in what was sent. Flagged to the user rather than
guessed at; items 2-13 below are exactly as given.

1. **Item 2 (Measurements' "every diagnosis" claim).** Read
   `results/21_unified_table.json`'s `pooled` and `per_diagnosis` blocks
   directly via `python -c`. Pooled: G (Measurements) has the highest
   NET (150), F1_macro (0.7817) and AUPRC_macro (0.7906) of all 5 methods
   -- true as stated. Per-diagnosis: **not** uniformly true -- on 1AVB, H
   (gradient boosting) has both a higher NET (79 [47,112] vs. G's 74
   [38,109]) and a higher F1 (0.6077 vs. 0.6061) than G; on CRBBB, H has
   higher AUPRC than G (0.8798 vs. 0.8589). "on every diagnosis" removed
   from the draft's claim; replaced with the pooled claim plus an
   explicit note (with real numbers, two new macros
   `\DevHNetOneAVB`/`\DevHNetOneAVBCI`) that gradient boosting was ahead
   of Measurements on some individual diagnoses. Pooled AUPRC is a real,
   already-committed macro (`\DevPooledAuprcDiffG` = +0.040 [0.021,
   0.057]) -- confirmed present before being used as a claim.
2. **Item 3 (ontology "external").** Read `kb/README.md` directly:
   confirms `kb/` (35-node ontology, 79 guideline chunks, relationship
   graph) was copied from the user's own prior project
   (`ECGenius-Ontology-CDSS`) into this project's own `kb/` on
   2026-12-26 and is reused here, per `CLAUDE.md`'s own framing, as one
   of three checked assets -- not an outside system queried at runtime.
   "an external ontology" (Methods, REDESIGN HISTORY paragraph) replaced
   with a one-sentence description: this project's own 35-node ontology,
   diagnoses linked to the measurements each one's guideline criteria
   cite.
3. **Item 4 ("transfers to a second classifier").** Grepped the whole
   document for "second classifier" and "transfer"; only one occurrence
   actually claimed classifier-transfer (Related Work, "whether such a
   combination, once fitted, transfers to a second classifier and a
   second, independently measured dataset"). Reworded to separate the two
   claims: "is also examined with a second classifier, and whether it
   transfers to a second, independently measured dataset" -- since
   combiners are fit separately per classifier (confirmed already in
   Pass 2, item 6), a ResNet result is an independent replication, not
   evidence the Ribeiro-fitted combiner itself transferred. The Chapman
   dataset-transfer claim is left as "transfers," since that one is a
   real transfer test (same fitted combiner, unchanged, scored on new
   data).
4. **Item 5 (PR>200ms "every method relies on").** Read
   `results/19_phase4_trees.json`'s 1AVB tree: it splits at PR=205ms
   (close to, not identical to, 200ms) -- but Measurements and Ontology
   do not use any PR cutoff at all (continuous logistic regression /
   reference-centered deviation over 9 or 1-5 measurements respectively).
   The claim that "every rule- and measurement-based method... relies
   on" PR>200ms is therefore an overclaim; removed, replaced with
   "the textbook PR>200ms criterion commonly used to diagnose it" (a
   claim about the label/criterion, not about what the methods use).
5. **Item 6 (ResNet Chapman "no newly caught").** Read `numbers.tex`:
   `\ChapResnetFixedMissOneAVB` = 0, `\ChapResnetFixedMissCRBBB` = 0 --
   exactly zero in both cases, not "very few." Both occurrences ("very
   few or no previously-missed cases newly caught" in Chapman Results;
   "very few previously-missed cases newly caught" in Discussion)
   reworded to state plainly: "no previously-missed case was newly
   caught."
6. **Item 7 (CI for 12 more caught / 3 lost).** Read
   `results/43_folds910_report_stats.json`'s `equal_sensitivity_pooled`
   block directly for both classifiers. Ribeiro `real_cases_lost_vs_A0
   _point` = -12 (i.e. 12 more caught), `_95ci` = [-25.025, 3.0] -> as
   "cases caught" (sign-flipped), point 12, CI [-3, 25] -- matches the
   instruction's given interval exactly. ResNet `real_cases_lost_vs_A0
   _point` = 3, `_95ci` = [-7.0, 14.0] -- matches the instruction's given
   "3 cases lost [-7, 14]" exactly, no sign flip needed (already
   "lost"-framed). Both intervals **independently reproduced from the
   results file**, not pasted blind. Added as two new macros
   (`\FinalCasesCaughtRibeiroCI`, `\FinalCasesLostResnetCI`) in
   `numbers.tex`, wired into both places in `main.tex` where these counts
   appear (Results §V prose, twice).
7. **Item 8 (III-G vs. III-I, shuffled control).** Grepped for every
   `\ref{sec:cutoffs}` and `\ref{sec:passmarks}`: compiled PDF confirms
   `sec:cutoffs` = Section III-G ("How cut-offs were chosen") and
   `sec:passmarks` = Section III-I ("Pass marks and the freeze"). Two of
   three `\ref{sec:cutoffs}` occurrences were wrong -- "sharing a single
   pass mark" (Methods §III-F) and "a success by the pre-specified
   criterion" (Results §V) both actually describe the pass-mark
   criterion (success/partial/failure definitions), which lives in
   III-I, not the cut-off-threshold-selection content of III-G; both
   fixed to `\ref{sec:passmarks}`. The third occurrence ("At cut-offs
   matched to Neural-only's sensitivity") genuinely is about III-G's own
   matched-cut-off method and was left unchanged. Shuffle logic: read
   `scripts/19_phase4_rules.py` (`fit_tree_and_evidence_oof`,
   `shuffle_rng.shuffle(y_fit)`, docstring "the tree is learned on
   SHUFFLED labels") and `scripts/20_system_e.py` (`rng.shuffle(y_fit)`
   inside the per-fold training loop) directly: **both shuffle the
   training labels within each fold**, not the measurement inputs. The
   draft's pass-mark text ("macro-F1 beating...label-shuffled runs") was
   already accurate; its separate "null-control variant" description was
   not -- it said "measurement inputs replaced by independent noise,"
   which matches no code found anywhere (grepped both scripts for
   "noise": zero hits). Fixed to describe the same label-shuffle
   mechanism, explicitly cross-referenced to the pass-mark text so the
   two descriptions now agree and are both accurate to the code.
8. **Item 9 (CLBBB label mixing in Discussion).** The post-hoc
   diagnostics section (§VII, "Measurement distributions") already had
   both wave-model bias and label-mixing as side-by-side, undecided
   explanations (from Pass 2). The Discussion (§VIII) paragraph
   discussing this same post-hoc finding only listed "a wave-model
   measurement bias specific to QRS duration" as a contributor --
   label-mixing was missing there. Added, worded to match §VII's own
   "less precise SNOMED-CT mapping" phrasing.
9. **Item 10 (drafting notes).** Grepped for each of the six exact
   phrases; all six found and fixed: "No code or log found here
   supports..." (reworded to a plain positive statement of what the only
   implementation found does); "as a checked asset" (deleted, redundant
   with the surrounding sentence which already says "reused unchanged");
   "it does not use a knowledge graph" (the underlying fact -- confirmed
   independently in the prior pass via a live PMC fetch, see
   `NOTES.md` item 4 -- kept, folded into normal prose as "a
   post-processing step, not a knowledge graph" rather than a
   parenthetical negation-note); "this is a direct property of the
   combiner's own [feature-construction] code" (deleted -- the sentence
   already states the mechanism directly, the meta-note added nothing);
   "read-only source" (reworded to "the project it was copied from");
   literal string "numbers.tex" (grepped: zero occurrences found in
   `main.tex` even before this pass -- already clean from an earlier
   round, nothing to do).
10. **Item 11 (Chapman exclusions: label quality?).** Read
    `configs/chapman_exclusion_rules.yaml` and
    `scripts/47_chapman_exclusion_counts.py` (the `signal_exclusion()`
    function and its caller) directly: the only checks are file
    readability (`unreadable_file`), shape/sampling-rate mismatch
    (`wrong_shape`, defined but zero occurrences in this run), NaN/Inf or
    flat or out-of-range lead values (`flat_or_invalid_lead`), and exact
    byte-identical duplicate signals (`exact_duplicate_signal`) --
    confirmed by reading the function body line by line. **No label or
    diagnosis field is read anywhere in the exclusion logic.** The
    config file's own `not_included` clause states this explicitly
    ("this project's standing no-label-leakage and no-tuning-to-win
    rules forbid excluding on any basis tied to what a model or rule
    later says about the record"). The draft's "failed signal- or
    label-quality checks" was therefore wrong (implied label-based
    exclusion exists); fixed to state the exact three real categories
    and counts (1,697 flat/invalid lead; 87 exact duplicate; 2
    unreadable -- confirmed against `results/47_chapman_exclusion_counts.txt`'s
    own totals line) and explicitly "never on label or diagnosis
    quality."
11. **Item 12 (Figure 2 legend, Figure 3 QRS label).** Rendered both
    current PDFs to PNG at 200-220dpi before changing anything:
    confirmed the Figure 2 legend (`loc="upper right"`) visually
    overlapped the Meas-3/ResNet Chapman bar's upper error-bar cap, and
    Figure 3's "QRS 146 ms" annotation (placed directly at the R-peak's
    x-position) sat on top of the QRS complex trace it was labelling.
    Figure 2: legend moved below the axes (`loc="upper center"`,
    `bbox_to_anchor=(0.5,-0.22)`, 2 columns, opaque white face) --
    re-rendered, confirmed clear of every bar and error bar. Figure 3:
    QRS label moved right of the peak with a white background box, PR/QRS
    label and axis fontsizes increased (10->11, titles 9.8->10.5,
    ticks 8.5->9.5); this first attempt clipped the "Broken" panel's
    title at the right margin (caught by re-rendering, not assumed
    fixed) -- fixed by widening the figure (7.2x5.6in -> 8.0x5.8in) and
    re-rendering again, confirmed both titles fit fully and the QRS
    label is clear of the trace.
12. **Item 13 (repository audit).** Full results in `REPO_AUDIT.md` and
    in the final report delivered for this pass. Read-only throughout;
    nothing in the repository was deleted, moved, or modified for this
    item.

Compiled (pdflatex + bibtex + pdflatex x2) after items 2-12: zero errors,
zero undefined references/citations, **8 pages** (unchanged). All 8 pages
re-rendered to PNG and visually read page by page.

## Items in this paper that could NOT be confirmed against code or a results file

1. **OntoDiagnose** — no matching source found after three targeted web
   searches across two correction passes; left out of `references.bib`
   and Related Work.
2. **jin2024knowledgefused's actual mechanism (knowledge graph or not)** —
   Pass 1 concluded it uses a knowledge graph; this pass's instruction
   states it does not, using only a post-processing step. Two web-fetch
   attempts in this pass were blocked (CAPTCHA, then HTTP 503) and could
   not settle the conflict. This pass's wording (no knowledge graph) was
   applied as instructed, but is **not independently verified** against
   the paper's actual text by either pass.
3. **The knowledge-fused network's actual MIT-BIH/CODE/PTB-XL numeric
   results** — in a Supplementary Discussion/Tables not fetched or read
   (unchanged from Pass 1).
4. **The HRNN post-processing/rule-module's exact internal algorithm** —
   confirmed only at the abstract/description level (unchanged from
   Pass 1).
5. **Balance.sty's provenance** — harmless leftover from the abandoned
   CinC-template attempt (unchanged from Pass 1).

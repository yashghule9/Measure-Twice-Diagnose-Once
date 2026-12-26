# Phase 2 — data preparation (part 1: PTB-XL metadata, labels, folds)

Date: 2026-12-26. Produced by `src/data/ptbxl_loader.py` + `src/data/folds.py`,
run against the downloaded `data/raw/ptbxl` (PTB-XL 1.0.3). Fold 10 was never
read (the fold lock raises if requested — tested in `tests/test_fold_lock.py`).

## Verified structure (not guessed)

- `ptbxl_database.csv`: 21,799 rows, 27 columns, index `ecg_id`. `scp_codes` is a
  stringified Python dict (`code -> likelihood 0-100`), parsed with
  `ast.literal_eval`. `strat_fold` is 1-10, patient-wise.
- `strat_fold` counts: 1=2175, 2=2181, 3=2192, 4=2174, 5=2174, 6=2173, 7=2176,
  8=2173, 9=2183, **10=2198 (not read)**.
- A sample 500 Hz record (`records500/00000/00001_hr`): `fs=500`, 12 leads,
  5000 samples (10 s), units mV, lead order
  `['I','II','III','AVR','AVL','AVF','V1','V2','V3','V4','V5','V6']`.
- `scp_statements.csv` confirms all five pilot/Phase-7 codes exist with the
  expected meaning: `NORM` (normal ECG), `1AVB` (first degree AV block,
  diagnostic), `CLBBB` (complete LBBB, diagnostic), `CRBBB` (complete RBBB,
  diagnostic), `AFIB` (atrial fibrillation, **rhythm**, not `diagnostic`).
  `LNGQT` (long QT, diagnostic) and `SBRAD` (sinus bradycardia, rhythm) also
  confirmed present for later phases.

## Positive-label counts, folds 1-9 only (19,601 records)

Two definitions per build-plan task 2.4: "present at all" (code appears in
`scp_codes`, any likelihood including 0) is the primary definition; "likelihood
≥ 50" is the side check.

| Code | Present at all | Likelihood ≥ 50 |
|---|---|---|
| NORM | 8,551 | 8,484 |
| 1AVB | 714 | 711 |
| CLBBB | 482 | 482 |
| CRBBB | 487 | 486 |
| AFIB | 1,362 | **40** |
| LNGQT | 106 | 105 |
| SBRAD | 573 | **0** |

**Found exactly the gap the build plan warned about (task 2.4's note on
likelihood 0):** `AFIB` and `SBRAD` are *rhythm* statements, not diagnostic
ones, and PTB-XL's annotators did not assign them meaningful likelihood values
— nearly all are recorded at likelihood 0 despite being genuinely present.
Filtering by likelihood ≥ 50 would silently drop 97% of AFIB cases and all
SBRAD cases. **"Present at all" is the only usable positive-label definition
for rhythm codes**; this matters for Phase 7 (AFIB, SBRAD) specifically, not
just as an abstract caveat. For the three diagnostic pilot codes (1AVB, CLBBB,
CRBBB) the two definitions agree almost exactly, as expected.

These counts are consistent with the build plan's own rough estimates (full-
dataset counts × 9/10): 1AVB ~718 vs. 714 found, CLBBB ~482 vs. 482, CRBBB ~488
vs. 487, AFIB ~1,363 vs. 1,362, LNGQT ~106 vs. 106 — close enough to confirm
the plan's table and this run are looking at the same population.

## Part 2: PTB-XL+ measurements (task 2.2-2.7)

PTB-XL+'s first extraction attempt was corrupted by a race I caused (renamed its
output directory while a backgrounded `unzip` was still writing to it). Re-
downloaded and re-extracted as one atomic job; verified complete against the
dataset's own `SHA256SUMS.txt` (file count matches exactly, and a random
20-file checksum spot-check all passed) before trusting it.

**Real column names** (`features/feature_description.csv`, cross-checked
against the actual CSV headers — not guessed): 12SL and Uni-G both already use
the canonical "Global" names directly as columns —
`PR_Int_Global, QRS_Dur_Global, QT_Int_Global, QT_IntBazett_Global,
QT_IntFridericia_Global, RR_Mean_Global, HR__Global`. ECGDeli uses different
per-lead naming (`PQ_Int_X` etc, no single "Global" PR/QRS/QT the same way) and
is kept only for the Phase 7 robustness check, per task 2.6.

**Join / duplicate / lost-row check** (`results/02_measurement_source_missingness.json`,
produced by `scripts/02_prepare_data.py`): no duplicate `ecg_id` in any of the
three sources. 12SL and ECGDeli have all 21,799 PTB-XL rows; **Uni-G is missing
4 records entirely**.

**Main measurement source: Uni-G**, chosen on folds 1-8 only (17,418 records),
before fold 9 was read, by total missing-cell count across the 7 core columns:

| Column | 12SL missing | Uni-G missing |
|---|---|---|
| PR_Int_Global | 1,615 (9.27%) | 4 (0.02%) |
| QRS_Dur_Global | 0 | 4 (0.02%) |
| QT_Int_Global | 0 | 4 (0.02%) |
| QT_IntBazett_Global | 0 | 4 (0.02%) |
| QT_IntFridericia_Global | 0 | 4 (0.02%) |
| RR_Mean_Global | 0 | 64 (0.37%) |
| HR__Global | 0 | 4 (0.02%) |

12SL's near-10% PR-interval gap is the deciding factor — almost certainly
records (plausibly AFIB and other rhythms where a PR interval isn't clinically
valid) where 12SL declines to report one at all, rather than reporting a wrong
one. See `PAPER_NOTES.md` for the dated decision record. 12SL is kept as the
Phase 7 robustness-check source, not discarded.

**Patient-fold leakage check** (`results/02_patient_fold_leakage_check.json`):
0 of 18,869 patients appear in more than one fold — PTB-XL's own `strat_fold`
is confirmed patient-wise, as documented.

**Banned-source guard** (task 2.7): `src/data/banned.py` documents the files
and columns rule-learning code must never read (`report`,
`initial_autogenerated_report`, `scp_codes` as a feature, and
`ptbxlplus/labels/{12sl,ptbxl}_statements.csv` — the automatic diagnostic
statements this project found alongside the measurements). Enforced today by
`tests/test_leakage_guards.py`; this is a guard for Phase 4 code that doesn't
exist yet, not a retroactive check.

All of Phase 2's `tests/` pass (7/7): fold-10 lock (4), patient-fold leakage
(1), banned-column guards (2).

## Not yet done

- Wave model run on folds 1-8 vs. Uni-G measurements, overall + per diagnosis
  (NORM/1AVB/CLBBB/CRBBB/AFIB) — next, see `reports/03_wave_model_vs_ptbxlplus.md`.

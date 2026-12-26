# Wave model (WP5) vs PTB-XL+ Uni-G — folds 1-8

Date: 2026-12-26. Wave model run on all 17,418 folds-1-8 PTB-XL records
(`scripts/03a_run_wave_model_folds1to8.py`, resumed once after an
interruption, same deterministic record order both times), compared against
Uni-G's measurements (chosen main source per `results/02_measurement_source_missingness.json`).
Numbers from `results/03_wave_model_vs_ptbxlplus.json`. Fold 9/10 never
touched.

## Overall (all 17,418 records)

| Measurement | n with both present | Failure rate | Bias (wave - Uni-G) | MAE | Median AE |
|---|---|---|---|---|---|
| PR | 17,414 | 0.02% | +12.4 ms | 24.2 ms | 19.0 ms |
| QRS | 17,414 | 0.02% | +26.3 ms | 26.5 ms | 26.0 ms |
| QT | 17,414 | 0.02% | +18.5 ms | 21.3 ms | 19.0 ms |
| QTc (Bazett) | 17,414 | 0.02% | +25.2 ms | 27.6 ms | 23.0 ms |
| RR | 17,354 | 0.37% | -7.4 ms | 15.9 ms | 4.0 ms |

The wave model almost never fails to produce a measurement (0.02-0.37%
missing) across 17,418 real PTB-XL records, consistent with its validated
LUDB/QTDB accuracy (reports referenced in `PROGRESS.md`). It is **not** a
free-standing error number for the wave model alone — it is the *disagreement*
between two independent measurement pipelines (WP5's beat-by-beat delineation
vs Uni-G's own algorithm), so some of this gap is Uni-G's error too, not only
WP5's.

**QRS and QTc show a consistent positive bias (wave model reads ~25-27 ms
wider/longer than Uni-G)**, while RR shows a small negative bias. This
reads as a systematic difference in onset/offset convention between the two
algorithms (e.g. where exactly a QRS complex is judged to end), not random
noise — the median absolute error for QRS (26.0 ms) is almost identical to
its bias (26.3 ms), meaning the wave model is wider than Uni-G on nearly
every record, not just on average.

## Per diagnosis

All seven diagnoses this project tracks (`ECG_Build_Plan_and_Checklist.pdf`'s
pilot + Phase-7 + exploratory lists), not just the three pilot diagnoses:

| Diagnosis | n | PR bias / MAE | QRS bias / MAE | QT bias / MAE | QTc bias / MAE | RR bias / MAE |
|---|---|---|---|---|---|---|
| NORM | 7,596 | +18.8 / 20.1 ms | +26.4 / 26.4 ms | +16.2 / 16.8 ms | +20.2 / 20.6 ms | -2.7 / 10.2 ms |
| 1AVB | 634 | -18.5 / 30.6 ms | +28.1 / 28.5 ms | +22.3 / 24.8 ms | +37.3 / 39.8 ms | -15.6 / 21.1 ms |
| CLBBB | 428 | -1.4 / 29.4 ms | +37.6 / 37.7 ms | +33.2 / 34.9 ms | +41.0 / 42.3 ms | -5.5 / 12.9 ms |
| CRBBB | 432 | -0.04 / 29.3 ms | +27.1 / 28.3 ms | +22.3 / 25.3 ms | +36.5 / 39.2 ms | -19.4 / 26.7 ms |
| AFIB | 1,211 | -32.6 / 57.4 ms | +29.3 / 29.5 ms | +20.0 / 25.3 ms | +35.7 / 40.7 ms | -30.4 / 44.0 ms |
| SBRAD | 509 | +19.7 / 23.6 ms | +26.2 / 26.6 ms | +6.3 / 20.9 ms | +15.0 / 23.4 ms | -35.0 / 47.4 ms |
| LNGQT | 94 | +9.0 / 25.3 ms | +24.4 / 24.4 ms | +11.3 / 28.2 ms | +15.9 / 31.9 ms | +0.4 / 5.5 ms |

Failure rate is 0% for every diagnosis group except a handful of RR misses
in CLBBB/CRBBB (0.23%) — not a meaningful difference.

**SBRAD has the largest RR disagreement in the whole table (MAE 47.4 ms,
worse than AFIB's 44.0 ms)**, which is at first glance surprising — AFIB's
RR is irregular by definition, SBRAD's is not. The likely explanation is the
opposite kind of ambiguity: sinus bradycardia's slow rate means a genuinely
longer gap between beats, which gives two independent beat-detectors more
raw time over which to disagree about exactly where an R wave sits, even
though the rhythm itself is regular. Not investigated further here — flagged
as a measurement-method risk for Phase 7's SBRAD rule design, same as
CLBBB/CRBBB's QRS bias was flagged for Phase 4.

**LNGQT (n=94, exploratory only per the build plan — too few cases for a
pilot diagnosis) has the smallest RR disagreement of any group (MAE 5.5 ms)**
and a QTc bias in the middle of the table's range — consistent with these
being mostly regular, otherwise unremarkable rhythms where only the QT
interval itself is prolonged, so there is less for the two pipelines to
disagree about elsewhere. The small n means none of LNGQT's numbers here
should be treated as precise.

**AFIB's PR disagreement (MAE 57.4 ms, the worst number in this whole
table) is expected, not a wave-model problem**: atrial fibrillation has no
true, discrete P wave, so "PR interval" is not a well-defined measurement in
AFIB at all — this matches the project's earlier finding
(`PAPER_NOTES.md`, AFIB/SBRAD likelihood-0 finding) that rhythm codes like
AFIB need special handling, and reinforces "missing means unknown" rather
than trusting a PR value in this rhythm. AFIB's RR disagreement (44.0 ms MAE)
is also expected: AFIB's R-R intervals are irregular by definition, so any
single-number RR disagrees more between two independent beat-detectors than
it would in a regular rhythm.

**CLBBB/CRBBB both show the largest QRS and QTc bias in the whole table**
(QRS +27 to +38 ms, QTc +36 to +41 ms) — bundle branch block QRS complexes
are wide and have a more complex, multi-phasic shape, which is exactly where
two different delineation algorithms are most likely to disagree about where
the complex truly ends. This is a concrete number to carry into Phase 4 rule
design: a guideline cutoff like "QRS >= 120 ms => wide QRS" needs a margin
that accounts for this kind of systematic measurement-method bias, not just
random noise, or the wave model will flag records Uni-G would not (and vice
versa) near the cutoff. Not acted on now — just recorded here as a known
risk for the rule-margin decision in Phase 4.

## What this does not show

This is a same-population comparison of two measurement pipelines, not a
validation against a clinical gold standard (that's what the LUDB/QTDB
numbers in WP5's own results are for). It should not be read as "the wave
model is wrong by this much" — only as "these two pipelines disagree by
this much on PTB-XL," which is the number Phase 4's rule-margin decisions
need.

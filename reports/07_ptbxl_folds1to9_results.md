# Ribeiro model on PTB-XL folds 1-9 (no retraining) — results

Date: 2026-12-26. Model run via `scripts/10_run_ribeiro_folds1to9.py` using
the settled conversion (`src/neural/ribeiro_convert.py`: resample 500->400Hz,
pad 48/48, reorder leads by name, scale x2.05 - see reports/06). All 19,601
folds-1-9 records processed, 0 errors. Predictions saved to
`results/10_ribeiro_predictions_folds1to9.csv`, fold column included.
**Fold 9 (2,183 records) is saved but not scored anywhere in this report**
— only folds 1-8 (17,418 records) are scored below. Fold 10 was never
requested (filter_folds would raise).

## Fold 1-8 metrics: 1AVB, CLBBB, CRBBB

Threshold for each class chosen by best-F1 on folds 1-8 only (same fold set
used to fit everything else so far — no fold 9/10 data used to pick
anything). `scripts/11_fold1to8_metrics.py`, `results/11_fold1to8_metrics.json`.

| Model class | PTB-XL code | n positives / total | AUROC | AUPRC | Best F1 | Threshold |
|---|---|---|---|---|---|---|
| 1dAVb | 1AVB | 634 / 17,418 (3.6%) | 0.964 | 0.533 | 0.562 | 0.343 |
| RBBB | CRBBB | 432 / 17,418 (2.5%) | 0.996 | 0.811 | 0.819 | 0.514 |
| LBBB | CLBBB | 428 / 17,418 (2.5%) | 0.998 | 0.924 | 0.874 | 0.600 |

AUROC is high for all three (0.96-0.998), confirming the model (trained
only on Brazilian data, never retrained) transfers well to PTB-XL by this
measure. AUPRC and F1 are lower, especially for 1AVB (AUPRC 0.533, F1
0.562) — expected at ~3.6% prevalence, and a reminder that AUROC alone
overstates how usable a classifier is at low prevalence; AUPRC/F1 are the
more honest numbers here.

## RBBB output vs incomplete RBBB (IRBBB)

Checked whether the model's `RBBB` output (one undifferentiated class, no
complete/incomplete split possible — reports/04) tracks PTB-XL's complete
(CRBBB) block specifically, or also fires on incomplete (IRBBB) block.
17,418 folds-1-8 records: 432 CRBBB-only, 894 IRBBB-only, 0 records coded
as both, 16,092 neither.

| Group | n | Mean RBBB probability | % above CRBBB's own threshold (0.514) |
|---|---|---|---|
| CRBBB only | 432 | 0.728 | 95.1% |
| IRBBB only | 894 | 0.129 | 14.3% |
| Neither | 16,092 | 0.003 | 0.2% |

**The model's RBBB output tracks complete RBBB specifically, not a mix of
complete and incomplete.** Mean probability is 5.6x higher for CRBBB than
IRBBB, and at CRBBB's own decision threshold, 95% of CRBBB cases are
flagged vs only 14% of IRBBB cases (vs 0.2% background rate). This confirms
the inference drafted in `reports/04_ribeiro_model_verification.md`
("RBBB≈CRBBB") with real numbers, though not perfectly: 14% of IRBBB cases
still cross the threshold, well above the 0.2% background rate, so the
separation is strong but not absolute.

## Headroom check: would a flat measurement cutoff help or hurt?

Using Uni-G (chosen main measurement source), folds 1-8 only, at each
class's own best-F1 model threshold above. `scripts/12_headroom_check.py`,
`results/12_headroom_check.json`. "Missed" = true positive by PTB-XL label,
model predicted negative. "Correct negative" = true negative, model
correctly predicted negative. No measurement was missing for any missed
case in any of the three classes (0/234, 0/21, 0/44); 4 of several thousand
correct negatives were missing the measurement in each case (Uni-G's known
~0.02% missingness, reports/02_data.md) - listed separately, never treated
as present.

| Class | Missed (FN) | FN crossing cutoff | Correct negatives (TN) | TN also crossing cutoff |
|---|---|---|---|---|
| 1AVB (PR >= 200ms) | 234 | 102 (43.6%) | 16,395 | 1,181 (7.2%) |
| CRBBB (QRS >= 120ms) | 21 | 12 (57.1%) | 16,825 | 1,335 (7.9%) |
| CLBBB (QRS >= 120ms) | 44 | 40 (90.9%) | 16,923 | 1,410 (8.3%) |

**There is real headroom, but a flat cutoff rule would do far more harm
than good if applied on its own.** For every missed case a flat cutoff
would recover, it would also flag many correct negatives as positive:

- 1AVB: 102 recoverable vs 1,181 new false positives (~11.6 false alarms
  per true case recovered)
- CRBBB: 12 recoverable vs 1,335 new false positives (~111 per recovered case)
- CLBBB: 40 recoverable vs 1,410 new false positives (~35 per recovered case)

CLBBB shows the strongest signal that measurement evidence matters (91% of
missed cases do have a wide QRS), consistent with LBBB's clinical
definition requiring QRS >=120ms almost by construction. But even there,
a blind cutoff is a bad trade on its own. **This is the central argument
for why Phase 4 needs more than a flat cutoff rule** — some combination of
the model's own (near-threshold) probability with the measurement, not a
measurement cutoff applied in isolation. Reported plainly, not smoothed
over, per the project's "report bad results too" rule.

## What is not yet done

Fold 9 predictions are saved (`results/10_ribeiro_predictions_folds1to9.csv`,
`strat_fold==9`, 2,183 records) but not scored anywhere above or elsewhere —
reserved for the Phase 5 pilot, per the fold discipline. No rule has been
written or learned. Stopping here per instruction, for review before
Phase 4 starts.

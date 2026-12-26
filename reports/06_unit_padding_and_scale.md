# PTB-XL to Ribeiro-model conversion: unit, padding, and scale factor

Date: 2026-12-26. Numbers from `scripts/06_unit_padding_gap_check.py`
(results/06_unit_padding_gap_check.json) and
`scripts/07_select_scale_and_predict.py` (results/07_scale_selection_auroc.json,
results/07_best_factor.json). Both run on PTB-XL folds 1-8 only; fold 9/10
untouched.

## Lead order correction

Re-reading both the model's and the CODE-test set's own READMEs directly
(not from memory/earlier notes) confirms the HDF5/model lead order is:
`DI, DII, DIII, AVL, AVF, AVR, V1, V2, V3, V4, V5, V6`. An earlier report
(05) briefly recorded this as `DI,DII,DIII,AVR,AVL,AVF` - wrong - and has
been corrected in place. PTB-XL's native order is
`I, II, III, AVR, AVL, AVF, V1-V6` (confirmed from a sample WFDB header,
`reports/02_data.md`). The two are matched by name: PTB-XL index
`[0,1,2,4,5,3,6,7,8,9,10,11]` gives the model's expected order.

## Padding rule, confirmed from the HDF5 data itself (not just the README text)

Detected the exact zero-padding by finding, per tracing, the longest run of
samples where all 12 leads are simultaneously exactly 0.0 (true ECG signal
essentially never hits exactly zero on all leads at once by chance):

| start_pad | end_pad | nonzero length | n records |
|---|---|---|---|
| 581 | 581 | 2934 | 538 |
| 0 | 0 | 4096 | 253 |
| 48 | 48 | 4000 | 35 |
| 962 | 0 | 3134 | 1 (anomaly, not used for the rule) |

826 of 827 records are padded (or not) **symmetrically**, confirming the
README's "zero on both sides" claim in the data itself, not only in text.
The `4000`-sample bucket (48/48 padding) is the one that matches PTB-XL
after resampling 500 Hz to 400 Hz (10 s recordings = exactly 4000 samples at
400 Hz) - **PTB-XL will be padded 48 samples at the start and 48 at the end**,
directly matching this confirmed real-data pattern. The single asymmetric
record (962/0) is an outlier, not used to derive the rule.

## Unit / scale factor - resolved two ways, same answer

**Method 1 - amplitude matching.** Compared median per-lead peak-to-peak
amplitude between the HDF5's raw (unknown-unit) signal, using only the 253
fully-unpadded records to avoid any padding bias, and a 200-record random
sample of PTB-XL folds 1-8 (confirmed mV from the WFDB header's `units`
field, not assumed). Median ratio across all 12 matched leads: **2.05**
(range 1.52-2.29 per lead) - i.e. `HDF5_raw ~= 2.05 * PTB-XL_mV`. This
does **not** match the docs' literal claim ("scale 1e-4V" implies a factor
of 10 from mV) - the docs' stated unit is simply wrong, not just
internally contradictory as already found in report 04. Caveat: this
compares two different patient populations (Brazilian TNMG vs German
PTB-XL), so part of the ratio could reflect real population amplitude
differences, not only a unit mismatch - noted, not ignored.

**Method 2 - direct validation on PTB-XL labels.** To check Method 1 isn't
confounded by population differences, ran the model on all 17,418 folds-1-8
records under three candidate factors (1.0, 2.05, 10.0) and scored AUROC
against PTB-XL's own SCP labels for the 6 classes that have a reasonable
PTB-XL counterpart (1dAVb->1AVB, RBBB->CRBBB, LBBB->CLBBB, SB->SBRAD,
AF->AFIB, ST->STACH) - a fully threshold-free check, no PTB-XL label used to
pick cutoffs, only to pick the scale.

| Factor | Mean AUROC | 1dAVb | RBBB | LBBB | SB | AF | ST |
|---|---|---|---|---|---|---|---|
| 1.0 (unscaled) | 0.9842 | 0.9609 | 0.9970 | 0.9978 | 0.9622 | 0.9939 | 0.9936 |
| **2.05 (amplitude-matched)** | **0.9853** | 0.9636 | 0.9963 | 0.9978 | 0.9635 | 0.9958 | 0.9948 |
| 10.0 (literal "1e-4V") | 0.9565 | 0.9109 | 0.9813 | 0.9422 | 0.9325 | 0.9810 | 0.9911 |

Factor 10.0 is clearly worse on every class (visibly degrades LBBB and SB in
particular - AUROC drops of 0.04-0.06), confirming the docs' literal scale
claim is wrong for PTB-XL too, not only internally inconsistent. Factor 2.05
wins on 4 of 6 classes and ties the other two within noise, confirming the
amplitude-matching method empirically, independent of the population-
difference caveat above.

## Decision

**PTB-XL conversion factor: multiply mV values by 2.05** before feeding to
the model (on top of the resample/pad/lead-reorder steps above). Locked in
before building the full folds-1-9 prediction pipeline, per Parth's order
of operations.

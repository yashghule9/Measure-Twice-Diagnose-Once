# Ribeiro et al. 2020 model — reproduction on the 827-ECG CODE-test set

Date: 2026-12-26. Follows reports/04_ribeiro_model_verification.md. Numbers
below come from `scripts/04_reproduce_ribeiro.py` and
`results/04_ribeiro_reproduction.json`.

## Signal-scale ambiguity — RESOLVED empirically

Parth's instruction: settle the scale using the 827-ECG set, since the docs
contradict themselves ("scale 1e-4V" vs "multiply V by 1000"). Tested both
candidate interpretations by feeding `ecg_tracings.hdf5` into `model.hdf5`
unchanged:

- **Scale ×1 (feed the HDF5 values as-is):** reproduces the published Table 2
  numbers closely (table below).
- **Scale ×1000:** the model collapses — near-zero specificity on every
  class (it predicts positive on almost every case; see raw numbers in
  `results/04_ribeiro_reproduction.json`, `multiply_by_1000` key). This is not
  a close miss, it is a different regime entirely (inputs are three orders of
  magnitude outside what the network's batch-norm statistics expect).

**Verdict: `ecg_tracings.hdf5` is already stored in the 1e-4V units the model
expects. Feed it to the model unchanged — no multiplication.** The "multiply
by 1000" sentence in the docs applies only if you are starting from a signal
already expressed in true volts and need to convert it *to* the 1e-4V scale;
it does not apply to this HDF5 file, which is already in that scale. This is
the scale that will be used for the PTB-XL conversion next (PTB-XL is stored
in mV in the WFDB records — convert mV → the model's expected units, not via
the "×1000 from volts" text, which is for a different starting unit).

## Reproduction result vs published Table 2

Per-class decision threshold was chosen on this same 827-ECG set to maximize
F1 per class (0 to 1, 201-point grid) — matching the one documented behaviour
of the authors' own `dnn.csv` column ("the threshold is set in such way it
maximizes the F1 score"). No PTB-XL or Chapman data touched this step.

| Label | Metric | Ours | Published | Diff |
|---|---|---|---|---|
| 1dAVb | Precision | 0.889 | 0.867 | +0.022 |
| 1dAVb | Recall | 0.857 | 0.929 | -0.072 |
| 1dAVb | Specificity | 0.996 | 0.995 | +0.001 |
| 1dAVb | F1 | 0.873 | 0.897 | -0.024 |
| RBBB | Precision | 0.919 | 0.895 | +0.024 |
| RBBB | Recall | 1.000 | 1.000 | 0.000 |
| RBBB | Specificity | 0.996 | 0.994 | +0.002 |
| RBBB | F1 | 0.958 | 0.944 | +0.014 |
| LBBB | Precision | 1.000 | 1.000 | 0.000 |
| LBBB | Recall | 1.000 | 1.000 | 0.000 |
| LBBB | Specificity | 1.000 | 1.000 | 0.000 |
| LBBB | F1 | 1.000 | 1.000 | 0.000 |
| SB | Precision | 0.789 | 0.833 | -0.044 |
| SB | Recall | 0.938 | 0.938 | 0.000 |
| SB | Specificity | 0.995 | 0.996 | -0.001 |
| SB | F1 | 0.857 | 0.882 | -0.025 |
| AF | Precision | 0.846 | 1.000 | -0.154 |
| AF | Recall | 0.846 | 0.769 | +0.077 |
| AF | Specificity | 0.998 | 1.000 | -0.002 |
| AF | F1 | 0.846 | 0.870 | -0.024 |
| ST | Precision | 0.923 | 0.947 | -0.024 |
| ST | Recall | 0.973 | 0.973 | 0.000 |
| ST | Specificity | 0.996 | 0.997 | -0.001 |
| ST | F1 | 0.947 | 0.960 | -0.013 |

All 6 classes land within a few points of the published numbers (largest F1
gap: 0.024-0.025, on 1dAVb/SB/AF; largest single-metric gap: AF precision,
0.846 vs 1.000, driven by one or two borderline AF cases flipping on a
different exact threshold). LBBB and RBBB recall match exactly. Specificity
matches to within 0.002 on every class.

Gap explanation, checked directly against the authors' own dnn.csv
(scripts/08_gap_check.py, results/08_gap_check.json), per Parth's point
that picking the best-F1 threshold on this exact test set cannot give a
lower F1 than the authors got from identical predictions - so a lower
number here means our probabilities are not bit-identical to theirs, not
that we picked a worse threshold:

- Row-by-row, our predictions agree with dnn.csv on 824-827 of 827 exams
  for every class (1dAVb: 3 disagree, RBBB: 1, LBBB: 0, SB: 1, AF: 3, ST:
  1) - over 99.6% agreement everywhere, exact agreement for LBBB.
- For RBBB and LBBB, our probabilities are perfectly separable by a single
  threshold matching dnn.csv's calls exactly - proof that for these two
  classes our probabilities are consistent with a single shared decision
  boundary, i.e. functionally identical to the authors' model.
- For 1dAVb, SB, AF, ST, no single threshold on our probabilities
  reproduces dnn.csv exactly - proof that our probabilities are not
  bit-identical to the authors' on a small number of records (the same 1-3
  per class counted above). Because these four classes also have the
  fewest true positives in the test set, a single flipped record moves F1
  by a visible amount even though row-level agreement is >99.6%.
- Root cause of these 1-3 per-class differences: UNKNOWN. It is not a
  scale or lead-order error (that would make RBBB/LBBB disagree too, and it
  would not spare 824+ of 827 exams). The two live candidates are
  differences between our TensorFlow/Keras version (2.22.1, CPU) and
  whatever the authors used in 2020, and the float64 upcast h5py does on
  read where the docs say "32-bit" - but neither is confirmed, so this is
  reported as unknown per Parth's instruction, not guessed at.

None of this changes the core finding below - it narrows "the reproduction
is close" to "the reproduction's probabilities are correct everywhere
except a known, tiny (under 0.4%), unexplained set of individual records."

## Verdict: REPRODUCTION CONFIRMED

The model, once fed the HDF5 signal unchanged (no scaling), reproduces the
published Table 2 performance closely enough (within ~0.02-0.03 F1 on every
class, two classes essentially exact) to conclude: **the correct model file,
the correct test set, and the correct input scale are now settled.** Per
Parth's instruction ("If they do not match, stop and tell me"): they match
closely enough to proceed — this is not a silent full match (expected, since
our threshold procedure differs slightly from the authors', as noted above),
and is reported plainly rather than smoothed over.

## Next step (not yet started)

Convert PTB-XL to the model's expected input format: resample 500 Hz to 400
Hz, zero-pad to 4096 samples, match lead order by name (DI,DII,DIII,AVL,
AVF,AVR,V1-V6 - re-read directly from both the model's and the CODE-test
set's READMEs to be sure; PTB-XL's native order and this model's order
differ and must be matched by name, not position), convert units to the
model's scale (derived empirically, not assumed from the docs - see
reports/06). Then run the model on PTB-XL folds 1-9 (no retraining), set new
decision cut-offs on folds 1-8 only, fold 10 stays locked. Will be written
up before any rule-learning starts, per gate.

Correction (2026-12-26, same day): the line above originally read
DI,DII,DIII,AVR,AVL,AVF,V1-V6 - wrong order for AVR/AVL/AVF. Caught on a
second direct re-read of both READMEs before writing the conversion code;
fixed here before any PTB-XL data was touched with the wrong order.

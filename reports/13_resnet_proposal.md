# Second classifier proposal: standard 1D ResNet on PTB-XL

**Not trained. Proposal only — waiting for Parth's OK before any training
run.** Benchmarked on this machine's actual GPU (not a spec-sheet estimate).

## Why a second classifier

The whole comparison so far (A0/C/E/G/H) has tested whether measurements
help *one specific* neural score - the pretrained Ribeiro model, trained on
a different population (Brazilian TNMG/CODE-study ECGs), never on PTB-XL.
A second classifier, trained directly on PTB-XL, answers a different
question: does the "measurements help" finding hold for a model that has
actually seen this population's data distribution, or is it specific to a
transplanted model. `src/neural/resnet1d.py` (built, not yet trained, kept
from the pre-pivot plan) is reused as-is.

## Architecture (already built, unchanged)

Standard ResNet-18-style 1D CNN, `src/neural/resnet1d.py`: stem (conv,
kernel 31, stride 2) → 4 stages of 2 residual blocks each (channels
64→128→256→512, kernel 15, stride 2 between stages) → global average pool →
linear head. 18.5M parameters (measured by running the file). This is a
standard design, structurally close to other published 1D ECG ResNets
(including Ribeiro et al.'s own architecture) — nothing novel, nothing
tuned for this project.

## Input / output

- **Input:** raw 12-lead PTB-XL signal at its native 500 Hz, 10 s
  (5000 samples) — no resampling, so no new conversion decision or risk is
  introduced (unlike the Ribeiro-model pipeline, which needed resampling,
  padding, and an empirical scale factor).
- **Output:** 3 sigmoid heads — **1AVB, CRBBB, CLBBB only**, matching the
  three diagnoses this project has scored everywhere else. A design
  decision, not a default: training on exactly the three already-compared
  diagnoses keeps this classifier directly comparable to the Ribeiro-model
  results without inventing a different label set.
- **Per-lead z-score normalization**, mean/std computed from the training
  part of each split only (never the held-out fold) — same no-leakage
  discipline as every other part of this project.

## Training settings ("standard", stated and justified, not tuned to win)

| Setting | Value | Why |
|---|---|---|
| Optimizer | AdamW, lr=1e-3, weight_decay=1e-2 | Standard default for this model family |
| LR schedule | ReduceLROnPlateau, factor 0.1, patience 5, monitors val macro-AUPRC | Standard, no manual tuning per label |
| Loss | BCEWithLogitsLoss, multi-label, `pos_weight` = inverse class prevalence per label | Standard technique for the ~2.5-3.6% positive rate of these three diagnoses — without it a trivial all-negative model scores deceptively well |
| Batch size | 64 | Confirmed to fit this machine's GPU with room to spare (1.23 GB peak of 6 GB) |
| Early stopping | Patience 10 epochs on val macro-AUPRC, max 50 epochs | Standard; stops training from the CV behavior, never from fold 9/10 |
| Seed | 42 | Matches `configs/seeds.yaml`, same as the rest of the project |

## Cross-validation scheme — the one place this project uses the PDF's
original 4-fold-pair OOF scheme, not leave-one-fold-out

Phase 4's rule-learning deliberately used 8-fold leave-one-out instead of
the build plan's literal "hold out {1,2}/{3,4}/{5,6}/{7,8} in turn" wording,
because no neural network was being retrained there (reports/10, PAPER_NOTES.md).
**Here, a real network genuinely is retrained per split**, which is exactly
what that wording was written for - so this proposal uses it as written:
4 independent trainings, each holding out one fold-pair (≈4,355 records) and
training on the other six folds (≈13,063 records), to produce out-of-fold
predictions across all of folds 1-8 without any record ever being scored by
a model that trained on it. A fifth, final model is then trained on all
17,418 folds-1-8 records for use on folds 9+10 (PDF 3.3) - its epoch count
chosen from the 4 CV runs' behavior, never from fold 9 or 10.

## Benchmark (measured on this machine's RTX 3050 6GB laptop GPU, not estimated)

| Batch size | sec/step | Peak GPU memory |
|---|---|---|
| 32 | 0.162 | 0.75 GB |
| 64 | 0.314 | 1.23 GB |
| 128 | 0.660 | 2.18 GB |

At batch size 64: ~204 steps/epoch for a 6-fold (13,063-record) CV training
split, ~272 steps/epoch for the full 17,418-record final model. Adding a
realistic ~30% overhead for real data loading (the benchmark above times
compute only, on random in-memory tensors):

| | sec/epoch (realistic) |
|---|---|
| CV split (13,063 records) | ~83 s |
| Final model (17,418 records) | ~111 s |

## Expected GPU time

Assuming early stopping typically triggers in the 20-40 epoch range for a
dataset this size (not measured yet - this is the one real uncertainty):

- 4 CV runs × ~30 epochs × 83 s ≈ **2.8 hours**
- 1 final model × ~30 epochs × 111 s ≈ **0.9 hours**
- **Total: roughly 3.5-4.5 hours** on this machine's GPU, plus whatever time
  is spent on data loading/checkpointing overhead not captured above.

This is a single-GPU, single-machine estimate with no other heavy process
running concurrently (this machine has previously hit system-memory
pressure under concurrent CPU+GPU load - see `PAPER_NOTES.md` - so training
should run alone, not alongside other scripts).

## What happens after training (not done yet)

Out-of-fold predictions from the 4 CV runs feed into the exact same A0/C/E/G/H
comparison already built (`scripts/21_unified_table.py`'s structure), so this
second classifier's own "does measurement help" result is directly
comparable to the Ribeiro-model one. No rule or combiner redesign is implied
by adding this classifier - it reuses the designs already tested (and the
ones that already failed), per Parth's "no third design" instruction, which
applies to rule/combiner designs, not to adding a second base classifier.

**Waiting for Parth's OK before running any part of this.**

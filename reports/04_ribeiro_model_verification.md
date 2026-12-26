# Ribeiro et al. 2020 pretrained model — provenance verification

Date: 2026-12-26. Replaces the ResNet-from-scratch plan for Phase 3's main
classifier, per Parth's instruction. Source: Ribeiro, A.H. et al., "Automatic
diagnosis of the 12-lead ECG using a deep neural network," *Nature
Communications* 11, 1760 (2020), doi:10.1038/s41467-020-15432-4 — read directly
from the arXiv preprint (1904.01949v2), not from secondhand summaries, plus the
GitHub repo (`antonior92/automatic-ecg-diagnosis`) and its two Zenodo records.

## Training-data exclusion of PTB-XL / Chapman — CONFIRMED

The paper states directly (§1.1, Methods): trained on **2,322,513 ECG records
from 1,676,384 patients across 811 counties in Minas Gerais, Brazil**,
collected by the Telehealth Network of Minas Gerais (TNMG) under the CODE
(Clinical Outcomes in Digital Electrocardiology) study. 98% train, 2% (~50,000
exams) validation. Neither PTB-XL nor Chapman-Shaoxing/Ningbo (nor any
PhysioNet corpus) is mentioned anywhere as a training, validation, or tuning
source in the paper, the README, or either Zenodo record. The training data
itself is restricted ("available upon request... non-commercial research
purposes only, DUA required") and was never redistributed as PTB-XL or
Chapman — a single-country Brazilian telehealth cohort is a structurally
different population with no plausible overlap. **This is a stronger
confirmation than LightV2's** (reports/00_lightv2_verification.md): it is the
peer-reviewed paper's own stated methodology, not an unverifiable code comment.

## Exact version and checksums

| Asset | Zenodo record | Version | File | Size | MD5 | License |
|---|---|---|---|---|---|---|
| Model weights | 10.5281/zenodo.3765717 (aliased from 3625017 in the README) | v1.0.2 | `model.zip` | 335.9 MB | `82cdf807d3ed9dbdf664a66466fb4589` | CC-BY-4.0 |
| CODE-test set | 10.5281/zenodo.3765780 (aliased from 3625006 in the README/paper) | v1.0.3 | `data.zip` | 218.2 MB | `cef8fe457abf4b8f66a34dc1269b4ced` | CC-BY-4.0 |

Both MD5s confirmed twice: once from the Zenodo page, once independently from
the download server's own `ETag` header on the direct file URL (matches
exactly). Code: `antonior92/automatic-ecg-diagnosis`, MIT licence (confirmed by
reading `LICENSE` directly).

Model contents (per the Zenodo description): main model `model.hdf5`, plus 10
seed-variant re-runs (`other_seeds/model_[1-10].hdf5`) and alternative-split
variants (`other_splits/`). The paper used the realization whose micro-average
precision (mAP) sits immediately above the median of 10 training runs
(mAP=0.951) — the README identifies this as the main `model.hdf5`.

## RBBB: single class, no complete/incomplete split — CONFIRMED

Both the paper (Table 1, Figure 1) and the README define `RBBB` as one
undifferentiated class ("right bundle branch block"), with no complete/
incomplete distinction anywhere in the paper, code, or test-set annotations
(`annotations/*.csv` columns are `1dAVb,RBBB,LBBB,SB,AF,ST` — six binary
columns, nothing finer). Mapping onto PTB-XL's `CRBBB`/`IRBBB` split will need
an explicit, stated choice (most likely: this model's `RBBB` approximates
PTB-XL's `CRBBB`, since the Brazilian training cohort's complete-block
prevalence (2.7%) is far more consistent with a "complete" definition than a
mix including incomplete block — but this is an inference, not a documented
fact, and will be reported as such, never asserted as certain).

## The signal-scale inconsistency Parth flagged — confirmed present, not yet resolved

The README and both Zenodo pages all repeat, verbatim: *"All signal are
represented as 32 bits floating point numbers at the scale 1e-4V: so if the
signal is in V it should be multiplied by 1000 before feeding it to the neural
network model."* Multiplying volts by 1000 gives millivolts (scale 1e-3 V), not
1e-4 V as stated — the two clauses contradict each other. This exact text is
reused unedited across the README and the model/test-set metadata, so it isn't
a one-off typo; it has never been corrected. **Per Parth's instruction, this
will be settled empirically**, using the fact that `data.zip` ships its own
`ecg_tracings.hdf5` and the exact published performance table (Table 2) to
reproduce against: whichever scale interpretation reproduces Table 2 is the
one used going forward. Not resolved in this report — done in
`reports/05_ribeiro_reproduction.md`, next.

## Architecture (for reference, not retrained)

Conv+BN+ReLU stem (filter length 16, 64 filters) → 4 residual blocks (2 conv
layers each, filter length 16, channels doubling by 64 every second block,
subsampled by 4 per block via max-pooling skip + 1×1 conv) → dense layer →
sigmoid (independent per-class probabilities, since classes aren't mutually
exclusive). Trained with Adam (lr=0.001, ÷10 after 7 stagnant epochs), 50
epochs, cross-entropy loss. All ECGs resampled to 400 Hz, zero-padded to 4096
samples (7-10 s source recordings).

## Published performance to reproduce (Table 2, DNN column only)

| Label | Precision | Recall | Specificity | F1 |
|---|---|---|---|---|
| 1dAVb | 0.867 | 0.929 | 0.995 | 0.897 |
| RBBB | 0.895 | 1.000 | 0.994 | 0.944 |
| LBBB | 1.000 | 1.000 | 1.000 | 1.000 |
| SB | 0.833 | 0.938 | 0.996 | 0.882 |
| AF | 1.000 | 0.769 | 1.000 | 0.870 |
| ST | 0.947 | 0.973 | 0.997 | 0.960 |

Downloading `model.zip` and `data.zip` now (checksummed on arrival); next
report covers the reproduction attempt.

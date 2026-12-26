"""Convert a PTB-XL 500 Hz, 12-lead, mV record into the input format the
pretrained Ribeiro et al. 2020 model expects. Every constant here is backed
by an empirical check, not assumed from the model's (self-contradictory,
partly wrong) documentation - see reports/04, 05, 06.

- Resample 500 Hz -> 400 Hz: resample_poly(up=4, down=5) is an exact
  rational resample for PTB-XL's fixed 10 s / 5000-sample records, giving
  exactly 4000 samples, no interpolation-ratio error.
- Pad 48 zero samples at the start and 48 at the end (4000 -> 4096),
  matching the padding rule found directly in the authors' own HDF5 data
  for same-length (4000-sample) recordings (reports/06).
- Reorder the 12 leads by name, PTB-XL's `I,II,III,AVR,AVL,AVF,V1-V6` to
  the model's `DI,DII,DIII,AVL,AVF,AVR,V1-V6` (re-read directly from both
  the model's and the CODE-test set's READMEs - reports/06 also corrects an
  earlier wrong note that had AVR/AVL/AVF out of order).
- Scale by RIBEIRO_SCALE_FACTOR: PTB-XL is in mV; the model's native HDF5
  file turned out to need no rescaling (reports/05), but its physical unit
  does not match PTB-XL's mV by a factor of 1. Settled by amplitude
  matching PTB-XL against the CODE-test HDF5, then confirmed independently
  as the best-AUROC choice among {1.0, 2.05, 10.0} on real PTB-XL labels
  (reports/06, results/07_scale_selection_auroc.json).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

PTBXL_LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
RIBEIRO_LEAD_ORDER = ["DI", "DII", "DIII", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]
PTBXL_TO_RIBEIRO_PERM = [0, 1, 2, 4, 5, 3, 6, 7, 8, 9, 10, 11]
assert [PTBXL_LEAD_ORDER[i] for i in PTBXL_TO_RIBEIRO_PERM] == \
    ["I", "II", "III", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]

RIBEIRO_PAD_SAMPLES = 48  # each side, 4000 -> 4096
RIBEIRO_SCALE_FACTOR = 2.05  # PTB-XL mV -> Ribeiro model's native scale


def ptbxl_to_ribeiro_input(sig_500hz_mv: np.ndarray) -> np.ndarray:
    """(5000, 12) PTB-XL-order signal, mV -> (4096, 12) Ribeiro-model-ready input."""
    if sig_500hz_mv.shape != (5000, 12):
        raise ValueError(f"expected (5000, 12), got {sig_500hz_mv.shape}")
    resampled = resample_poly(sig_500hz_mv, up=4, down=5, axis=0)  # (4000, 12)
    padded = np.pad(resampled, ((RIBEIRO_PAD_SAMPLES, RIBEIRO_PAD_SAMPLES), (0, 0)))
    reordered = padded[:, PTBXL_TO_RIBEIRO_PERM]
    return (reordered * RIBEIRO_SCALE_FACTOR).astype(np.float32)

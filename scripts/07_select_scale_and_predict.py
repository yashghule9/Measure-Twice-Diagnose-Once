"""Settle the exact PTB-XL -> Ribeiro-model scale factor empirically, then
(once settled) run the model on all of folds 1-9 and save predictions.

Candidate factors tested on folds 1-8 only, scored against PTB-XL's own SCP
labels for the 6 classes the model can be checked against:
  1dAVb->1AVB, RBBB->CRBBB, LBBB->CLBBB, SB->SBRAD, AF->AFIB, ST->STACH
via AUROC (threshold-free, so this is a fair comparison between scales
without pre-committing to any cutoff). The amplitude-matched factor from
scripts/06 (~2.05) is one candidate; 1.0 (no scaling) and 10.0 (the literal
"1e-4V means x10 from mV" reading of the docs) are the other two.

Conversion applied to every PTB-XL record, scale-independent part done once:
  1. Resample 500Hz -> 400Hz: exact rational resample_poly(up=4, down=5) -
     5000 samples -> exactly 4000, no interpolation error from a non-integer
     ratio.
  2. Zero-pad 48 samples at start and 48 at end -> 4096 samples. This matches
     the padding rule found empirically in the authors' own HDF5 file for
     4000-sample-length recordings (scripts/06_unit_padding_gap_check.py).
  3. Reorder the 12 leads by NAME to the model's documented order
     DI,DII,DIII,AVL,AVF,AVR,V1-V6 (confirmed from both the model and
     CODE-test READMEs, re-read directly - NOT AVR,AVL,AVF as an earlier
     report mistakenly recorded; that report is corrected alongside this).
  4. Multiply by the candidate scale factor.

Processed in chunks to stay inside this machine's tight free memory.
"""
import json
import sys
import numpy as np
import pandas as pd
import wfdb
from scipy.signal import resample_poly
from sklearn.metrics import roc_auc_score
from tensorflow.keras.models import load_model

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label, PTBXL_LEAD_ORDER
from src.data.folds import filter_folds, TRAIN_FOLDS, PILOT_FOLD

PTBXL_DIR = "data/raw/ptbxl"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
SCP_FOR_CLASS = {"1dAVb": "1AVB", "RBBB": "CRBBB", "LBBB": "CLBBB",
                  "SB": "SBRAD", "AF": "AFIB", "ST": "STACH"}

# PTB-XL order -> model order (DI,DII,DIII,AVL,AVF,AVR,V1-V6), matched by name
PTBXL_TO_MODEL_PERM = [0, 1, 2, 4, 5, 3, 6, 7, 8, 9, 10, 11]
assert [PTBXL_LEAD_ORDER[i] for i in PTBXL_TO_MODEL_PERM] == \
    ["I", "II", "III", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]

CANDIDATE_FACTORS = [1.0, 2.05, 10.0]
CHUNK = 1000


def to_model_input(sig_500hz_mv: np.ndarray) -> np.ndarray:
    """(5000, 12) PTB-XL order, mV -> (4096, 12) model lead order, unscaled."""
    resampled = resample_poly(sig_500hz_mv, up=4, down=5, axis=0)  # (4000, 12)
    assert resampled.shape[0] == 4000
    padded = np.pad(resampled, ((48, 48), (0, 0)))  # (4096, 12)
    return padded[:, PTBXL_TO_MODEL_PERM].astype(np.float32)


def iter_batches(meta_df, chunk=CHUNK):
    ids = meta_df.index.to_numpy()
    for start in range(0, len(ids), chunk):
        batch_ids = ids[start:start + chunk]
        sigs = np.zeros((len(batch_ids), 4096, 12), dtype=np.float32)
        for i, ecg_id in enumerate(batch_ids):
            row = meta_df.loc[ecg_id]
            rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
            assert rec.units[0].lower() == "mv"
            assert rec.sig_name == PTBXL_LEAD_ORDER
            sigs[i] = to_model_input(rec.p_signal)
        yield batch_ids, sigs


def predict_all(model, meta_df, factor, chunk=CHUNK):
    n = len(meta_df)
    probs = np.zeros((n, len(CLASSES)), dtype=np.float32)
    ids = np.zeros(n, dtype=meta_df.index.dtype)
    pos = 0
    for batch_ids, sigs in iter_batches(meta_df, chunk):
        p = model.predict(sigs * factor, batch_size=32, verbose=0)
        probs[pos:pos + len(batch_ids)] = p
        ids[pos:pos + len(batch_ids)] = batch_ids
        pos += len(batch_ids)
        print(f"  factor={factor}: {pos}/{n}", flush=True)
    return ids, probs


def main():
    print("Loading model...")
    model = load_model(MODEL_PATH, compile=False)
    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    print(f"folds 1-8: {len(meta18)} records")

    labels = {cls: positive_label(meta18, scp).to_numpy() for cls, scp in SCP_FOR_CLASS.items()}
    for cls, y in labels.items():
        print(f"  {cls} ({SCP_FOR_CLASS[cls]}): {int(y.sum())} positives / {len(y)}")

    results = {}
    for factor in CANDIDATE_FACTORS:
        print(f"\n=== factor {factor} ===")
        ids, probs = predict_all(model, meta18, factor)
        aurocs = {}
        for i, cls in enumerate(CLASSES):
            y = labels[cls]
            if y.sum() == 0 or y.sum() == len(y):
                aurocs[cls] = None
                continue
            aurocs[cls] = float(roc_auc_score(y, probs[:, i]))
        results[factor] = aurocs
        print(f"  AUROC: {aurocs}")

    with open("results/07_scale_selection_auroc.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nWrote results/07_scale_selection_auroc.json")

    mean_auroc = {f: np.mean([v for v in aurocs.values() if v is not None]) for f, aurocs in results.items()}
    best_factor = max(mean_auroc, key=mean_auroc.get)
    print(f"\nMean AUROC per factor: {mean_auroc}")
    print(f"Best factor: {best_factor}")
    with open("results/07_best_factor.json", "w") as f:
        json.dump({"best_factor": best_factor, "mean_auroc_per_factor": mean_auroc}, f, indent=2)


if __name__ == "__main__":
    main()

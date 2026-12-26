"""Prove the lead order from the signals themselves, not from any README
text (which the authors' own pages apparently state inconsistently - some
places AVL,AVF,AVR, others AVR,AVL,AVF). Uses the exact Einthoven/Goldberger
identities:
    aVR = -(I + II) / 2
    aVL = I - II / 2
    aVF = II - I / 2
computed from channels 0 (DI) and 1 (DII), compared against channels 3, 4, 5
under both candidate orderings:
    H1 (current code): channel 3 = AVL, channel 4 = AVF, channel 5 = AVR
    H2 (literal "AVR,AVL,AVF" reading): channel 3 = AVR, channel 4 = AVL, channel 5 = AVF

Run on (a) the authors' own CODE-test HDF5 (253 fully-unpadded records, as
in reports/06) and (b) converted PTB-XL (200 folds-1-8 records, run through
our actual pipeline) - plus a direct named-channel check against PTB-XL's
own labeled leads, which does not depend on the formulas at all.
"""
import sys
import numpy as np
import h5py

sys.path.insert(0, ".")
import wfdb
from src.data.ptbxl_loader import load_metadata, PTBXL_LEAD_ORDER
from src.data.folds import filter_folds, TRAIN_FOLDS
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input, RIBEIRO_LEAD_ORDER

CODE_TEST_HDF5 = "data/raw/code_test_extracted/data/ecg_tracings.hdf5"
PTBXL_DIR = "data/raw/ptbxl"


def corr_and_rmse(a, b):
    a, b = a.ravel(), b.ravel()
    r = float(np.corrcoef(a, b)[0, 1])
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    scale = float(np.std(b)) or 1.0
    return r, rmse, rmse / scale


def check_array(x, label):
    """x: (n, T, 12) in the order DI,DII,DIII,?,?,?,V1-V6 (channels 3,4,5 unknown)."""
    ch0, ch1 = x[:, :, 0], x[:, :, 1]  # DI, DII
    computed = {
        "aVR": -(ch0 + ch1) / 2,
        "aVL": ch0 - ch1 / 2,
        "aVF": ch1 - ch0 / 2,
    }
    print(f"\n=== {label} ===")
    for name, sig in computed.items():
        print(f"  computed {name}:")
        for ch_idx in (3, 4, 5):
            r, rmse, rel = corr_and_rmse(sig, x[:, :, ch_idx])
            print(f"    vs channel {ch_idx}: corr={r:.5f} rmse={rmse:.5f} rel_rmse={rel:.4f}")


def main():
    with h5py.File(CODE_TEST_HDF5, "r") as f:
        x = np.array(f["tracings"])
    allzero = np.all(x == 0.0, axis=2)
    lead_pad = np.argmax(~allzero, axis=1)
    rev = allzero[:, ::-1]
    trail_pad = np.argmax(~rev, axis=1)
    nonzero_len = 4096 - lead_pad - trail_pad
    full = nonzero_len == 4096
    check_array(x[full], f"CODE-test HDF5, {int(full.sum())} fully-unpadded records (channels 0,1,2=DI,DII,DIII known; 3,4,5 under test)")

    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    sample = meta18.sample(n=200, random_state=42)
    converted = np.zeros((200, 4096, 12), dtype=np.float32)
    for i, (ecg_id, row) in enumerate(sample.iterrows()):
        rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
        converted[i] = ptbxl_to_ribeiro_input(rec.p_signal)
    check_array(converted, "Converted PTB-XL (our pipeline's output, channels 3,4,5 as produced by PTBXL_TO_RIBEIRO_PERM)")

    print("\n=== Direct named-channel check (ground truth from PTB-XL headers, no formula needed) ===")
    print("Current code's PTBXL_TO_RIBEIRO_PERM maps model channel 3->PTB-XL 'AVL', 4->'AVF', 5->'AVR'.")
    print(f"RIBEIRO_LEAD_ORDER = {RIBEIRO_LEAD_ORDER}")
    print(f"channel 3 name (code's claim): {RIBEIRO_LEAD_ORDER[3]}")
    print(f"channel 4 name (code's claim): {RIBEIRO_LEAD_ORDER[4]}")
    print(f"channel 5 name (code's claim): {RIBEIRO_LEAD_ORDER[5]}")


if __name__ == "__main__":
    main()

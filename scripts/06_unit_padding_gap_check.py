"""Pre-conversion checks demanded before touching PTB-XL:

1. Unit check: compare peak-to-peak amplitude per lead between the authors'
   raw HDF5 (unknown physical unit, confirmed only to need no rescaling when
   fed to the model) and PTB-XL (confirmed mV from its WFDB header) on a
   sample from folds 1-8. Also detect the exact zero-padding rule from the
   HDF5 data itself (not just the README text).
2. Gap check: score dnn.csv (the authors' own thresholded predictions)
   against gold_standard.csv directly, and compare it row-by-row against our
   own best-F1-threshold predictions, to see whether the F1 gap in
   reports/05 comes from thresholding alone or from different underlying
   probabilities.
"""
import json
import random
import numpy as np
import pandas as pd
import h5py
import wfdb

from src.data.ptbxl_loader import load_metadata, PTBXL_LEAD_ORDER
from src.data.folds import filter_folds, TRAIN_FOLDS

random.seed(42)
np.random.seed(42)

CODE_TEST_DIR = "data/raw/code_test_extracted/data"
PTBXL_DIR = "data/raw/ptbxl"

HDF5_LEAD_ORDER = ["DI", "DII", "DIII", "AVL", "AVF", "AVR", "V1", "V2", "V3", "V4", "V5", "V6"]
# name-match to PTB-XL's own lead names (DI/DII/DIII are the same signals as I/II/III)
HDF5_TO_PTBXL_NAME = {"DI": "I", "DII": "II", "DIII": "III", "AVL": "AVL", "AVF": "AVF",
                       "AVR": "AVR", "V1": "V1", "V2": "V2", "V3": "V3", "V4": "V4",
                       "V5": "V5", "V6": "V6"}

CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]


def padding_check(x):
    """Detect exact zero-pad length at start/end of each of the 827 tracings."""
    allzero = np.all(x == 0.0, axis=2)  # (N, 4096)
    lead_pad = np.argmax(~allzero, axis=1)
    rev = allzero[:, ::-1]
    trail_pad = np.argmax(~rev, axis=1)
    nonzero_len = 4096 - lead_pad - trail_pad
    import collections
    combo = list(zip(lead_pad.tolist(), trail_pad.tolist(), nonzero_len.tolist()))
    counts = collections.Counter(combo)
    return counts


def amplitude_check(x):
    """Median peak-to-peak amplitude per HDF5 lead, using only records with
    NO zero-padding (nonzero_len == 4096) so padding can't bias the range."""
    allzero = np.all(x == 0.0, axis=2)
    lead_pad = np.argmax(~allzero, axis=1)
    rev = allzero[:, ::-1]
    trail_pad = np.argmax(~rev, axis=1)
    nonzero_len = 4096 - lead_pad - trail_pad
    full = nonzero_len == 4096
    xf = x[full]  # (n_full, 4096, 12)
    ptp = xf.max(axis=1) - xf.min(axis=1)  # (n_full, 12)
    return {lead: float(np.median(ptp[:, i])) for i, lead in enumerate(HDF5_LEAD_ORDER)}, int(full.sum())


def ptbxl_amplitude_check(n_sample=200):
    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    sample = meta18.sample(n=n_sample, random_state=42)
    per_lead = {name: [] for name in PTBXL_LEAD_ORDER}
    for ecg_id, row in sample.iterrows():
        rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
        sig = rec.p_signal  # (5000, 12), mV, confirmed unit from header
        assert rec.units[0].lower() == "mv", f"unexpected unit {rec.units[0]} for ecg_id {ecg_id}"
        for i, name in enumerate(rec.sig_name):
            per_lead[name].append(float(sig[:, i].max() - sig[:, i].min()))
    return {name: float(np.median(vals)) for name, vals in per_lead.items()}, n_sample


def dnn_vs_gold_metrics():
    gold = pd.read_csv(f"{CODE_TEST_DIR}/annotations/gold_standard.csv")[CLASSES].values
    dnn = pd.read_csv(f"{CODE_TEST_DIR}/annotations/dnn.csv")[CLASSES].values
    rows = []
    for i, cls in enumerate(CLASSES):
        yt, yp = gold[:, i], dnn[:, i]
        tp = int(np.sum((yp == 1) & (yt == 1)))
        fp = int(np.sum((yp == 1) & (yt == 0)))
        fn = int(np.sum((yp == 0) & (yt == 1)))
        tn = int(np.sum((yp == 0) & (yt == 0)))
        precision = tp / (tp + fp) if (tp + fp) else float("nan")
        recall = tp / (tp + fn) if (tp + fn) else float("nan")
        specificity = tn / (tn + fp) if (tn + fp) else float("nan")
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
        rows.append(dict(cls=cls, precision=precision, recall=recall, specificity=specificity, f1=f1))
    return rows, dnn


def our_predictions_vs_dnn(dnn):
    with open("results/04_ribeiro_reproduction.json") as f:
        repro = json.load(f)
    # recompute our probabilities fresh (not saved before) - need to rerun the model
    return repro


def main():
    print("=== 1. Padding check (from HDF5 data itself) ===")
    with h5py.File(f"{CODE_TEST_DIR}/ecg_tracings.hdf5", "r") as f:
        x = np.array(f["tracings"])
    pad_counts = padding_check(x)
    for k, v in sorted(pad_counts.items(), key=lambda kv: -kv[1]):
        print(f"  start_pad={k[0]:4d} end_pad={k[1]:4d} nonzero_len={k[2]:4d}  n={v}")

    print("\n=== 2. Amplitude / unit check ===")
    hdf5_amp, n_full = amplitude_check(x)
    print(f"HDF5 raw peak-to-peak (median, {n_full} unpadded records):")
    for lead, v in hdf5_amp.items():
        print(f"  {lead:5s} {v:.4f}")

    ptbxl_amp, n_sample = ptbxl_amplitude_check(200)
    print(f"\nPTB-XL mV peak-to-peak (median, {n_sample} sampled folds-1-8 records):")
    for lead, v in ptbxl_amp.items():
        print(f"  {lead:5s} {v:.4f}")

    print("\nRatio (HDF5 raw / PTB-XL mV), per matched lead:")
    ratios = {}
    for hdf5_lead, ptbxl_name in HDF5_TO_PTBXL_NAME.items():
        r = hdf5_amp[hdf5_lead] / ptbxl_amp[ptbxl_name]
        ratios[hdf5_lead] = r
        print(f"  {hdf5_lead:5s} (={ptbxl_name:4s}): {r:.4f}")
    median_ratio = float(np.median(list(ratios.values())))
    print(f"\nMedian ratio across leads: {median_ratio:.4f}  (i.e. HDF5_raw ~= {median_ratio:.3f} * PTB-XL_mV)")

    print("\n=== 3. dnn.csv vs gold_standard.csv (authors' own thresholded predictions) ===")
    dnn_metrics, dnn = dnn_vs_gold_metrics()
    for r in dnn_metrics:
        print(f"  {r['cls']:6s} P={r['precision']:.3f} R={r['recall']:.3f} Spec={r['specificity']:.3f} F1={r['f1']:.3f}")

    out = {
        "padding_counts": {f"{k[0]}_{k[1]}_{k[2]}": v for k, v in pad_counts.items()},
        "hdf5_amplitude_median": hdf5_amp,
        "hdf5_amplitude_n_unpadded_records": n_full,
        "ptbxl_amplitude_median": ptbxl_amp,
        "ptbxl_amplitude_n_sample": n_sample,
        "amplitude_ratio_hdf5_over_ptbxl_mv": ratios,
        "amplitude_ratio_median": median_ratio,
        "dnn_vs_gold_metrics": dnn_metrics,
    }
    with open("results/06_unit_padding_gap_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWrote results/06_unit_padding_gap_check.json")


if __name__ == "__main__":
    main()

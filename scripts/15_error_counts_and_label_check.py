"""Step 3 (error counts) and step 5 (label check), folds 1-8 only.

Step 3: full confusion matrix (TP/FN/FP/TN) per diagnosis at each class's
own best-F1 threshold (from results/11_fold1to8_metrics.json). For false
alarms (FP), also count how many have the measurement BELOW the clinical
cutoff (PR<=200ms for 1AVB, QRS<120ms for CLBBB/CRBBB) - i.e. false alarms
the measurement itself would not have made either, vs ones where model and
a measurement rule would agree.

Step 5: for 1AVB only, a direct check of label quality against the
clinical PR>200ms definition - how many records have PR>200ms but are not
labeled 1AVB, and how many are labeled 1AVB but have PR<=200ms. This is
independent of the model entirely.
"""
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxlplus_loader import core_measurements

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"

CHECKS = [
    ("1dAVb", "1AVB", "PR_Int_Global", 200),
    ("RBBB", "CRBBB", "QRS_Dur_Global", 120),
    ("LBBB", "CLBBB", "QRS_Dur_Global", 120),
]


def main():
    with open("results/11_fold1to8_metrics.json") as f:
        metrics = json.load(f)
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig = core_measurements(PTBXLPLUS_DIR, "unig")

    print("=== Step 3: error counts (confusion matrix) per diagnosis ===")
    report3 = {}
    for model_cls, scp_code, meas_col, cutoff in CHECKS:
        key = f"{model_cls}_vs_{scp_code}"
        threshold = metrics[key]["best_threshold"]
        y = positive_label(meta8, scp_code).to_numpy().astype(bool)
        p = preds8[model_cls].to_numpy()
        pred_pos = p >= threshold

        tp = int((y & pred_pos).sum())
        fn = int((y & ~pred_pos).sum())
        fp = int((~y & pred_pos).sum())
        tn = int((~y & ~pred_pos).sum())

        meas = unig[meas_col].reindex(preds8.index)
        has_meas = meas.notna().to_numpy()
        meas_val = meas.to_numpy()
        fp_mask = (~y & pred_pos)
        fp_below_cutoff = int((fp_mask & has_meas & (meas_val < cutoff)).sum())
        fp_above_cutoff = int((fp_mask & has_meas & (meas_val >= cutoff)).sum())
        fp_missing_meas = int((fp_mask & ~has_meas).sum())

        report3[key] = {
            "threshold": threshold, "TP": tp, "FN": fn, "FP": fp, "TN": tn,
            "FP_measurement_below_cutoff": fp_below_cutoff,
            "FP_measurement_above_cutoff": fp_above_cutoff,
            "FP_measurement_missing": fp_missing_meas,
        }
        print(f"\n{key} (threshold={threshold:.3f}): TP={tp} FN={fn} FP={fp} TN={tn}")
        print(f"  of {fp} false alarms: {fp_below_cutoff} have {meas_col}<{cutoff} "
              f"(measurement disagrees with the model's false alarm), "
              f"{fp_above_cutoff} have {meas_col}>={cutoff} (measurement agrees), "
              f"{fp_missing_meas} missing measurement")

    print("\n=== Step 5: label check (1AVB only, independent of the model) ===")
    y_1avb = positive_label(meta8, "1AVB").to_numpy().astype(bool)
    pr = unig["PR_Int_Global"].reindex(preds8.index)
    has_pr = pr.notna().to_numpy()
    pr_val = pr.to_numpy()

    long_pr_not_labeled = int((has_pr & (pr_val > 200) & ~y_1avb).sum())
    labeled_not_long_pr = int((has_pr & (pr_val <= 200) & y_1avb).sum())
    n_long_pr = int((has_pr & (pr_val > 200)).sum())
    n_labeled = int(y_1avb.sum())

    report5 = {
        "n_records_with_PR_over_200ms": n_long_pr,
        "of_those_not_labeled_1AVB": long_pr_not_labeled,
        "n_records_labeled_1AVB": n_labeled,
        "of_those_PR_le_200ms_or_missing": int(n_labeled - int((has_pr & (pr_val > 200) & y_1avb).sum())),
        "of_those_PR_le_200ms_present": labeled_not_long_pr,
    }
    print(f"Records with PR>200ms: {n_long_pr}, of which {long_pr_not_labeled} are NOT labeled 1AVB "
          f"({long_pr_not_labeled/n_long_pr*100:.1f}%)")
    print(f"Records labeled 1AVB: {n_labeled}, of which {labeled_not_long_pr} have PR<=200ms "
          f"({labeled_not_long_pr/n_labeled*100:.1f}%)")

    with open("results/15_error_counts_and_label_check.json", "w") as f:
        json.dump({"step3_error_counts": report3, "step5_label_check": report5}, f, indent=2)
    print("\nWrote results/15_error_counts_and_label_check.json")


if __name__ == "__main__":
    main()

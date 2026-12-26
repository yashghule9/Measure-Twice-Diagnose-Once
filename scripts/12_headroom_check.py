"""Headroom check (folds 1-8 only): would a simple measurement-based rule
(PR>=200ms for 1AVB, QRS>=120ms for CLBBB/CRBBB) add real signal on top of
the Ribeiro model, or would it just add new false positives? Uses Uni-G
(the chosen main measurement source, reports/02_data.md). Missing
measurements are reported separately, never treated as present-but-normal
("missing means unknown")."""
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

# (model class, scp code, measurement column, cutoff, comparison)
CHECKS = [
    ("1dAVb", "1AVB", "PR_Int_Global", 200, "ge"),
    ("RBBB", "CRBBB", "QRS_Dur_Global", 120, "ge"),
    ("LBBB", "CLBBB", "QRS_Dur_Global", 120, "ge"),
]


def main():
    with open("results/11_fold1to8_metrics.json") as f:
        metrics = json.load(f)

    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig = core_measurements(PTBXLPLUS_DIR, "unig")

    report = {}
    for model_cls, scp_code, meas_col, cutoff, _ in CHECKS:
        key = f"{model_cls}_vs_{scp_code}"
        threshold = metrics[key]["best_threshold"]
        y = positive_label(meta8, scp_code).to_numpy().astype(bool)
        p = preds8[model_cls].to_numpy()
        pred_pos = p >= threshold

        meas = unig[meas_col].reindex(preds8.index)
        has_meas = meas.notna().to_numpy()
        meas_val = meas.to_numpy()

        missed = y & ~pred_pos  # false negatives at the model's own best-F1 threshold
        correct_neg = ~y & ~pred_pos  # true negatives the model got right

        n_missed = int(missed.sum())
        n_missed_meas_missing = int((missed & ~has_meas).sum())
        n_missed_meas_present = int((missed & has_meas).sum())
        n_missed_crosses_cutoff = int((missed & has_meas & (meas_val >= cutoff)).sum())

        n_correct_neg = int(correct_neg.sum())
        n_correct_neg_meas_missing = int((correct_neg & ~has_meas).sum())
        n_correct_neg_meas_present = int((correct_neg & has_meas).sum())
        n_correct_neg_crosses_cutoff = int((correct_neg & has_meas & (meas_val >= cutoff)).sum())

        report[key] = {
            "measurement": meas_col, "cutoff_ms": cutoff, "model_threshold_used": threshold,
            "n_missed_total": n_missed,
            "n_missed_measurement_missing": n_missed_meas_missing,
            "n_missed_measurement_present": n_missed_meas_present,
            "n_missed_crosses_cutoff": n_missed_crosses_cutoff,
            "n_correct_negatives_total": n_correct_neg,
            "n_correct_negatives_measurement_missing": n_correct_neg_meas_missing,
            "n_correct_negatives_measurement_present": n_correct_neg_meas_present,
            "n_correct_negatives_crosses_cutoff_RISK": n_correct_neg_crosses_cutoff,
        }
        print(f"\n{key} (measurement={meas_col}, cutoff>={cutoff}ms, model threshold={threshold:.3f}):")
        print(f"  missed (false negatives): {n_missed} total, "
              f"{n_missed_meas_missing} missing measurement, "
              f"{n_missed_crosses_cutoff}/{n_missed_meas_present} with measurement present cross the cutoff")
        print(f"  correct negatives: {n_correct_neg} total, "
              f"{n_correct_neg_meas_missing} missing measurement, "
              f"{n_correct_neg_crosses_cutoff}/{n_correct_neg_meas_present} with measurement present ALSO cross the cutoff (rule risk)")

    with open("results/12_headroom_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote results/12_headroom_check.json")


if __name__ == "__main__":
    main()

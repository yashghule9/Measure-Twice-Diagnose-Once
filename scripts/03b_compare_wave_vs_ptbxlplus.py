"""Compare the wave model's predictions (folds 1-8) against PTB-XL+'s Uni-G
measurements: overall, and per diagnosis (NORM, 1AVB, CLBBB, CRBBB, AFIB).

Bias = predicted - reference (signed, mean). MAE = mean absolute error.
Median AE = median absolute error. A record counts as a failure for a given
measurement if either side is missing (model produced None, or Uni-G has NaN)
-- "missing means unknown", never imputed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.ptbxlplus_loader import load_source
from src.data.folds import filter_folds, TRAIN_FOLDS

PTBXL_DIR = Path("data/raw/ptbxl")
PTBXLPLUS_DIR = Path("data/raw/ptbxlplus")
PRED_CSV = Path("results/03_wave_model_predictions_folds1to8.csv")
OUT_JSON = Path("results/03_wave_model_vs_ptbxlplus.json")

# (predicted column, reference column, display name)
MEASUREMENT_PAIRS = [
    ("pr_ms", "PR_Int_Global", "PR"),
    ("qrs_ms", "QRS_Dur_Global", "QRS"),
    ("qt_ms", "QT_Int_Global", "QT"),
    ("qtc_bazett_ms", "QT_IntBazett_Global", "QTc_Bazett"),
    ("rr_ms", "RR_Mean_Global", "RR"),
]

DIAGNOSES = ["NORM", "1AVB", "CLBBB", "CRBBB", "AFIB", "SBRAD", "LNGQT"]


def compute_stats(pred: pd.Series, ref: pd.Series) -> dict:
    both = pred.notna() & ref.notna()
    n_total = len(pred)
    n_both = int(both.sum())
    if n_both == 0:
        return {"n_total": n_total, "n_both_present": 0, "failure_rate_pct": 100.0}
    diff = (pred[both] - ref[both]).astype(float)
    return {
        "n_total": n_total,
        "n_both_present": n_both,
        "failure_rate_pct": round(100 * (1 - n_both / n_total), 2),
        "bias_ms": round(float(diff.mean()), 2),
        "mae_ms": round(float(diff.abs().mean()), 2),
        "median_ae_ms": round(float(diff.abs().median()), 2),
    }


def main():
    pred = pd.read_csv(PRED_CSV, index_col="ecg_id")
    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    ref = load_source(PTBXLPLUS_DIR, "unig")

    joined = meta18.join(pred, how="left").join(ref, how="left", rsuffix="_ref")

    report = {"n_records_folds1to8": len(joined)}

    report["overall"] = {
        name: compute_stats(joined[pcol], joined[rcol])
        for pcol, rcol, name in MEASUREMENT_PAIRS
    }

    report["per_diagnosis"] = {}
    for dx in DIAGNOSES:
        mask = positive_label(joined, dx, min_likelihood=0.0)
        subset = joined[mask]
        report["per_diagnosis"][dx] = {
            "n_records": int(mask.sum()),
            "measurements": {
                name: compute_stats(subset[pcol], subset[rcol])
                for pcol, rcol, name in MEASUREMENT_PAIRS
            },
        }

    # Error-type breakdown: how many predictions raised an exception
    n_exceptions = int((pred["error"].fillna("") != "").sum()) if "error" in pred.columns else None
    report["n_exceptions_during_prediction"] = n_exceptions

    OUT_JSON.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

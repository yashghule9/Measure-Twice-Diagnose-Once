"""Phase 2 data preparation: label counts, measurement-source missingness,
and the source choice. Writes everything it reports to results/*.json so
reports/02_data.md has a file behind every number.

Never touches fold 10 (uses src/data/folds.filter_folds, which would raise).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.ptbxlplus_loader import load_source, CORE_GLOBAL_COLUMNS
from src.data.folds import filter_folds, ALL_UNLOCKED_FOLDS, TRAIN_FOLDS

PTBXL_DIR = Path("data/raw/ptbxl")
PTBXLPLUS_DIR = Path("data/raw/ptbxlplus")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

PILOT_CODES = ["NORM", "1AVB", "CLBBB", "CRBBB", "AFIB", "LNGQT", "SBRAD"]


def main():
    meta = load_metadata(PTBXL_DIR)
    meta19 = filter_folds(meta, folds=list(ALL_UNLOCKED_FOLDS))  # folds 1-9
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))         # folds 1-8

    # --- label counts, folds 1-9 (task 2.5) ---
    label_counts = {}
    for code in PILOT_CODES:
        pos_any = positive_label(meta19, code, min_likelihood=0.0)
        pos_50 = positive_label(meta19, code, min_likelihood=50.0)
        label_counts[code] = {
            "present_at_all": int(pos_any.sum()),
            "likelihood_ge_50": int(pos_50.sum()),
        }
    (RESULTS_DIR / "02_label_counts_folds1to9.json").write_text(
        json.dumps({"n_records_folds1to9": len(meta19), "counts": label_counts}, indent=2)
    )

    # --- join checks + source missingness, folds 1-8 only (tasks 2.3, 2.6) ---
    source_report = {"n_records_folds1to8": len(meta18)}
    for src in ("12sl", "unig", "ecgdeli"):
        feat = load_source(PTBXLPLUS_DIR, src)
        source_report[src] = {
            "total_rows_in_source": int(len(feat)),
            "duplicate_ecg_id": int(feat.index.duplicated().sum()),
            "ids_in_folds1to8_missing_from_source_entirely": int(
                meta18.index.difference(feat.index).size
            ),
        }
        if src in ("12sl", "unig"):
            joined = meta18.join(feat[CORE_GLOBAL_COLUMNS], how="left")
            missingness = {
                col: {
                    "n_missing": int(joined[col].isna().sum()),
                    "pct_missing": round(100 * joined[col].isna().sum() / len(joined), 3),
                }
                for col in CORE_GLOBAL_COLUMNS
            }
            source_report[src]["core_column_missingness_folds1to8"] = missingness

    # Choice rule: lower total missing cell-count across CORE_GLOBAL_COLUMNS wins.
    def total_missing(src):
        m = source_report[src]["core_column_missingness_folds1to8"]
        return sum(v["n_missing"] for v in m.values())

    chosen = "12sl" if total_missing("12sl") < total_missing("unig") else "unig"
    source_report["chosen_main_source"] = chosen
    source_report["choice_rule"] = (
        "lower total missing-cell count across CORE_GLOBAL_COLUMNS on folds 1-8"
    )

    (RESULTS_DIR / "02_measurement_source_missingness.json").write_text(
        json.dumps(source_report, indent=2)
    )

    # --- patient-fold leakage check (task 2.7) ---
    folds_per_patient = meta.groupby("patient_id")["strat_fold"].nunique()
    leakage_report = {
        "n_patients": int(len(folds_per_patient)),
        "n_patients_in_more_than_one_fold": int((folds_per_patient > 1).sum()),
    }
    (RESULTS_DIR / "02_patient_fold_leakage_check.json").write_text(
        json.dumps(leakage_report, indent=2)
    )

    print("chosen_main_source:", chosen)
    print("wrote results/02_label_counts_folds1to9.json")
    print("wrote results/02_measurement_source_missingness.json")
    print("wrote results/02_patient_fold_leakage_check.json")


if __name__ == "__main__":
    main()

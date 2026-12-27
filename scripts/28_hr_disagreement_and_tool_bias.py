"""Tasks 1 and 3 of Parth's latest instruction. Report only - the wave
model is not changed, corrected or retrained here.

Task 1: for ALL folds 1-8 records (not just SBRAD), by diagnosis, count how
often the wave model's derived heart rate differs from Uni-G's HR__Global
by more than 20% (relative to Uni-G's value). This is the quality-check
proposal's replacement - the proposal itself was not approved (a tall
ectopic beat could flag normal beats; T-waves can be taller than QRS), so
the wave model's output is reported as-is, with the extra-beat problem
named as a limitation, not corrected.

Task 3: compare the wave model's PR and QRS against all three PTB-XL+
sources (Uni-G, 12SL, ECGDeli), not just Uni-G, to see whether the bias
seen in results/25_same_tool_and_bias.json is specific to Uni-G or shared
across measurement tools.
"""
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import filter_folds, TRAIN_FOLDS

PTBXL_DIR = "data/raw/ptbxl"
WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
OUT_JSON = "results/28_hr_disagreement_and_tool_bias.json"

SOURCES = {
    "unig": "data/raw/ptbxlplus/features/unig_features.csv",
    "12sl": "data/raw/ptbxlplus/features/12sl_features.csv",
    "ecgdeli": "data/raw/ptbxlplus/features/ecgdeli_features.csv",
}
NEEDED_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]

DIAGNOSES = ["NORM", "1AVB", "CRBBB", "CLBBB", "AFIB", "SBRAD", "LNGQT"]


def bias_spread(a, b):
    both = ~np.isnan(a) & ~np.isnan(b)
    n = int(both.sum())
    if n == 0:
        return {"n": 0}
    diff = a[both] - b[both]
    return {"n": n, "bias": round(float(np.mean(diff)), 2), "spread_sd": round(float(np.std(diff)), 2),
             "mae": round(float(np.mean(np.abs(diff))), 2)}


def main():
    meta = filter_folds(load_metadata(PTBXL_DIR), list(TRAIN_FOLDS))
    wave = pd.read_csv(WAVE_CSV, index_col="ecg_id").reindex(meta.index)
    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)

    # --- load each source's needed columns only (usecols, never the full file) ---
    src_data = {}
    for name, path in SOURCES.items():
        header = pd.read_csv(path, nrows=0).columns
        usecols = ["ecg_id"] + [c for c in NEEDED_COLS if c in header]
        df = pd.read_csv(path, usecols=usecols, index_col="ecg_id").reindex(meta.index)
        src_data[name] = df
        print(f"{name}: columns found = {[c for c in NEEDED_COLS if c in header]}", flush=True)

    report = {"task1_hr_disagreement_gt20pct": {}, "task3_wave_vs_each_source": {}}

    # --- Task 1: HR disagreement > 20%, all records + by diagnosis, wave vs Uni-G ---
    hr_unig = src_data["unig"]["HR__Global"].to_numpy()
    both = ~np.isnan(hr_wave) & ~np.isnan(hr_unig) & (hr_unig > 0)
    rel_diff = np.abs(hr_wave - hr_unig) / hr_unig
    gt20 = both & (rel_diff > 0.20)

    def hr_stats(mask):
        m = mask & both
        n_both = int(m.sum())
        n_gt20 = int((gt20 & mask).sum())
        return {"n_both_present": n_both, "n_gt20pct": n_gt20,
                "pct_gt20pct": round(100 * n_gt20 / n_both, 2) if n_both else None}

    report["task1_hr_disagreement_gt20pct"]["ALL_FOLDS1TO8"] = hr_stats(np.ones(len(meta), dtype=bool))
    for dx in DIAGNOSES:
        mask = positive_label(meta, dx, min_likelihood=0.0).to_numpy()
        report["task1_hr_disagreement_gt20pct"][dx] = {**hr_stats(mask), "n_records": int(mask.sum())}

    # --- Task 3: wave vs each of the three sources, PR/QRS, overall + by diagnosis ---
    for name, df in src_data.items():
        pr_col = df["PR_Int_Global"].to_numpy() if "PR_Int_Global" in df.columns else np.full(len(meta), np.nan)
        qrs_col = df["QRS_Dur_Global"].to_numpy() if "QRS_Dur_Global" in df.columns else np.full(len(meta), np.nan)
        entry = {"overall": {"PR": bias_spread(wave["pr_ms"].to_numpy(), pr_col),
                              "QRS": bias_spread(wave["qrs_ms"].to_numpy(), qrs_col)},
                 "by_diagnosis": {}}
        for dx in ["NORM", "1AVB", "CRBBB", "CLBBB"]:
            mask = positive_label(meta, dx, min_likelihood=0.0).to_numpy()
            entry["by_diagnosis"][dx] = {
                "PR": bias_spread(wave["pr_ms"].to_numpy()[mask], pr_col[mask]),
                "QRS": bias_spread(wave["qrs_ms"].to_numpy()[mask], qrs_col[mask]),
            }
        report["task3_wave_vs_each_source"][name] = entry

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

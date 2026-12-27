"""Run the wave model (ecgenius-wp5, unmodified, read-only source) on an
explicit list of folds, for G-lite(wave model) on folds 9/10 - the third
script final_test_plan.md's freeze package flagged as missing. Extends
scripts/03a_run_wave_model_folds1to8.py's pattern to arbitrary folds.

    python scripts/34_predict_wave_model_folds.py --reproduce-test
        Re-measures a 20-record sample of already-measured folds 1-8
        records and diffs against results/03_wave_model_predictions_folds1to8.csv.
        Software test only - folds 1-8 are already unlocked.

    python scripts/34_predict_wave_model_folds.py --folds 9,10 --allow-fold9 --allow-fold10
        The real run - NOT executed by this session; folds 9/10 stay
        locked until Parth says GO.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import argparse
import numpy as np
import pandas as pd
import torch
import wfdb

from ecgenius.measure.pipeline import load_model, measure_record

from src.data.ptbxl_loader import load_metadata
from src.data.folds import filter_folds

PTBXL_DIR = Path("data/raw/ptbxl")
CHECKPOINT = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt")
EXISTING_CSV = Path("results/03_wave_model_predictions_folds1to8.csv")
FIELDS = ["ecg_id", "n_beats", "rr_ms", "pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "axis_deg", "error"]
NUMERIC_FIELDS = [f for f in FIELDS if f not in ("ecg_id", "error")]


def measure_ids(model, device, meta_sub):
    rows = []
    for ecg_id, row in meta_sub.iterrows():
        record_row = {"ecg_id": ecg_id, "error": ""}
        try:
            path = str(PTBXL_DIR / row["filename_hr"])
            rec = wfdb.rdrecord(path)
            summary, _beats = measure_record(
                rec.p_signal, fs=rec.fs, lead_names=[s.lower() for s in rec.sig_name],
                model=model, device=device,
            )
            record_row.update({k: summary.get(k) for k in NUMERIC_FIELDS})
        except Exception as e:  # noqa: BLE001 - record the failure, don't crash the run
            record_row["error"] = f"{type(e).__name__}: {e}"
        rows.append(record_row)
    return pd.DataFrame(rows).set_index("ecg_id")


def reproduce_test(n=20):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CHECKPOINT, device=device)
    existing = pd.read_csv(EXISTING_CSV, index_col="ecg_id")
    ok_existing = existing[existing["error"].fillna("") == ""]
    sample_ids = ok_existing.sample(n=min(n, len(ok_existing)), random_state=42).index
    meta = load_metadata(PTBXL_DIR)
    fresh = measure_ids(model, device, meta.loc[sample_ids])
    max_diff = 0.0
    mismatches = 0
    for ecg_id in sample_ids:
        if fresh.loc[ecg_id, "error"]:
            print(f"  ecg_id {ecg_id}: fresh run errored: {fresh.loc[ecg_id, 'error']}")
            mismatches += 1
            continue
        for col in NUMERIC_FIELDS:
            old, new = existing.loc[ecg_id, col], fresh.loc[ecg_id, col]
            if pd.isna(old) and pd.isna(new):
                continue
            d = abs(float(old) - float(new))
            max_diff = max(max_diff, d)
            if d > 1e-4:
                mismatches += 1
    print(f"max|diff| across {len(sample_ids)} records: {max_diff:.6f}; mismatches (>1e-4): {mismatches}/{len(sample_ids)}")
    if mismatches == 0:
        print("REPRODUCTION PASSED: script 34 reproduces script 03a's already-saved wave-model measurements.")
    else:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce-test", action="store_true")
    ap.add_argument("--folds", default="")
    ap.add_argument("--allow-fold9", action="store_true")
    ap.add_argument("--allow-fold10", action="store_true")
    args = ap.parse_args()

    if args.reproduce_test:
        reproduce_test()
        return

    folds = [int(x) for x in args.folds.split(",") if x]
    if not folds:
        print("Pass --folds or --reproduce-test.", file=sys.stderr)
        sys.exit(1)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CHECKPOINT, device=device)
    meta = load_metadata(PTBXL_DIR)
    sub = filter_folds(meta, folds, allow_fold9=args.allow_fold9, allow_fold10=args.allow_fold10)
    print(f"folds={folds}: {len(sub)} records")
    out = measure_ids(model, device, sub)
    out.insert(0, "strat_fold", sub["strat_fold"].to_numpy())
    tag = "".join(str(f) for f in sorted(folds))
    out_path = f"results/34_wave_model_predictions_folds{tag}.csv"
    out.to_csv(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

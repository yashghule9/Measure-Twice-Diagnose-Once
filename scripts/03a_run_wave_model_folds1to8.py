"""Run the wave model (ecgenius-wp5's ResUNet pipeline, unmodified, read-only
source) on PTB-XL folds 1-8 and save raw per-record predictions. Fold 9/10 are
never touched here — this is purely a measurement-accuracy check, not pilot
scoring.

Matches leads by name (lower-cased PTB-XL names against wp5's lowercase
convention), never by position, per Parth's instruction.
"""

from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import wfdb

from ecgenius.measure.pipeline import load_model, measure_record

from src.data.ptbxl_loader import load_metadata
from src.data.folds import filter_folds, TRAIN_FOLDS

PTBXL_DIR = Path("data/raw/ptbxl")
CHECKPOINT = Path(
    r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt"
)
OUT_CSV = Path("results/03_wave_model_predictions_folds1to8.csv")

FIELDS = ["ecg_id", "n_beats", "rr_ms", "pr_ms", "qrs_ms", "qt_ms", "qtc_bazett_ms", "qtc_fridericia_ms", "axis_deg", "error"]


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    model = load_model(CHECKPOINT, device=device)

    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))  # folds 1-8, fold 10 never requested
    print("records to process:", len(meta18))

    # Resume support: if OUT_CSV already has rows from a prior (interrupted) run,
    # skip that many records instead of starting over - same deterministic row
    # order each time since meta18 is built the same way every run.
    n_done = 0
    if OUT_CSV.exists():
        with open(OUT_CSV) as f:
            n_done = max(sum(1 for _ in f) - 1, 0)  # minus header
    meta18 = meta18.iloc[n_done:]
    print(f"resuming after {n_done} already-written rows; {len(meta18)} left")

    OUT_CSV.parent.mkdir(exist_ok=True)
    t0 = time.time()
    n_errors = 0
    mode = "a" if n_done > 0 else "w"
    with open(OUT_CSV, mode, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if n_done == 0:
            writer.writeheader()
        for i, (ecg_id, row) in enumerate(meta18.iterrows()):
            record_row = {"ecg_id": ecg_id, "error": ""}
            try:
                path = str(PTBXL_DIR / row["filename_hr"])
                rec = wfdb.rdrecord(path)
                signal = rec.p_signal
                lead_names = [s.lower() for s in rec.sig_name]
                summary, _beats = measure_record(
                    signal, fs=rec.fs, lead_names=lead_names, model=model, device=device
                )
                record_row.update({k: summary.get(k) for k in FIELDS if k not in ("ecg_id", "error")})
            except Exception as e:  # noqa: BLE001 - we want every failure recorded, not crashing the run
                n_errors += 1
                record_row["error"] = f"{type(e).__name__}: {e}"
            writer.writerow(record_row)

            if (i + 1) % 500 == 0:
                elapsed = time.time() - t0
                rate = (i + 1) / elapsed
                remaining = (len(meta18) - (i + 1)) / rate
                print(f"{i+1}/{len(meta18)}  errors={n_errors}  elapsed={elapsed/60:.1f}min  eta={remaining/60:.1f}min")

    print(f"done. total_errors={n_errors}  total_time={(time.time()-t0)/60:.1f}min")
    print(f"wrote {OUT_CSV}")


if __name__ == "__main__":
    main()

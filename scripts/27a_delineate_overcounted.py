"""Step 1 of task 3: re-run the wave model (CPU) on the 10 picked SBRAD
records, save per-beat QRS peak positions + the raw lead-II signal to disk.
No matplotlib here, to keep this process's import footprint small while it
runs alongside the GPU training job."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, ".")

from ecgenius.measure.pipeline import load_model, delineate_record
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER

PTBXL_DIR = Path("data/raw/ptbxl")
CHECKPOINT = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt")
OUT_DIR = Path("results/27_overcounted_signals")
OUT_DIR.mkdir(exist_ok=True)

picked = pd.read_csv("results/26_picked_sbrad_overcounted.csv", index_col="ecg_id")
model = load_model(CHECKPOINT, device="cpu")
rows = []

for ecg_id, row in picked.iterrows():
    rec = wfdb.rdrecord(str(PTBXL_DIR / row["filename_hr"]))
    sig = rec.p_signal
    lead_names = [n.lower() for n in PTBXL_LEAD_ORDER]
    events_by_lead, physical_by_lead = delineate_record(sig, fs=500.0, lead_names=lead_names, model=model, device="cpu")

    ref_lead = "ii"
    physical = physical_by_lead[ref_lead]
    qrs_events = [ae.event for ae in events_by_lead[ref_lead] if ae.event.wave == "QRS"]
    peak_samples = sorted(e.peak for e in qrs_events)
    n_beats = len(peak_samples)

    rr_series = (np.diff(peak_samples) / 500.0 * 1000.0) if n_beats > 1 else np.array([])
    median_rr = float(np.median(rr_series)) if len(rr_series) else float("nan")
    short_outliers = int(np.sum(rr_series < 0.6 * median_rr)) if len(rr_series) else 0

    np.save(OUT_DIR / f"ecg_{ecg_id}_signal.npy", physical.astype(np.float32))
    np.save(OUT_DIR / f"ecg_{ecg_id}_peaks.npy", np.array(peak_samples, dtype=np.int64))

    rows.append({"ecg_id": ecg_id, "n_beats_recomputed": n_beats, "n_beats_from_csv": row["n_beats"],
                 "median_rr_from_peaks_ms": median_rr, "n_short_rr_outliers_lt_60pct_median": short_outliers,
                 "rr_series_ms": ";".join(f"{x:.1f}" for x in rr_series.tolist())})
    print(ecg_id, n_beats, short_outliers, flush=True)

out = pd.DataFrame(rows).set_index("ecg_id")
out.to_csv("results/27_overcounted_beat_detail.csv")
print("done")

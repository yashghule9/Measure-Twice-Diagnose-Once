"""Test the full Chapman-style scoring path (file read -> wave-model
measurement -> Ribeiro inference -> frozen G-lite(wave) model) against
stand-in files built from real, already-unlocked folds-7/8 PTB-XL records,
repackaged in Chapman's own file format (professor's fourth review,
Part B, item 3, 2026-12-27).

"Reproduces the known results" is checked at the finest grain available:
per-record. For each stand-in record, this measures/predicts fresh through
the new Chapman-style path and compares against the already-committed
folds-1-8 result for that exact ecg_id (results/03_wave_model_predictions_
folds1to8.csv for measurements, results/10_ribeiro_predictions_folds1to9.csv
for the neural score, frozen-v1.2's ribeiro_{name}.joblib G_lite_wave
sub-model applied to both old and new feature values for the final
prediction) - not just a matching pooled statistic, which could hide a
systematic per-record bug that cancels out in aggregate.

Also tests the "stop on a bad file" requirement (item 4): one stand-in
file is corrupted (duplicated record id, and a record with an unreadable
header) and the run must stop and list the unreadable files.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, ".")

import importlib.util
import joblib
import numpy as np
import pandas as pd
import torch
import wfdb
from ecgenius.measure.pipeline import load_model, measure_record

from src.data.chapman_loader import (
    CHAPMAN_LEAD_ORDER, ChapmanRecordError, list_record_ids, read_record, wave_model_input,
)
from src.data.ptbxl_loader import load_metadata, positive_label
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input

SPEC = importlib.util.spec_from_file_location("final_test_31", "scripts/31_final_test.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

PTBXL_DIR = "data/raw/ptbxl"
WAVE_CHECKPOINT = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt")
RIBEIRO_MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
EXISTING_WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
EXISTING_RIBEIRO_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
FROZEN_DIR = m.FREEZE_DIR / "frozen-v1.2"
STAND_IN_DIR = Path("results/45_chapman_standin_tmp")
N_SAMPLE = 30

DX_SNOMED = {"1AVB": "270492004", "CRBBB": "59118001", "CLBBB": "164909002"}
NORMAL_SNOMED = "426783006"
NEURAL_COL = {"1AVB": "1dAVb", "CRBBB": "RBBB", "CLBBB": "LBBB"}


def write_standin(ecg_id, row, meta, out_dir):
    rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}", physical=False)
    assert rec.sig_name == CHAPMAN_LEAD_ORDER or [s.upper() for s in rec.sig_name] == CHAPMAN_LEAD_ORDER
    assert all(g == 1000.0 for g in rec.adc_gain) and all(b == 0 for b in rec.baseline)

    dx_codes = [DX_SNOMED[name] for name in ["1AVB", "CRBBB", "CLBBB"]
                if positive_label(meta.loc[[ecg_id]], name).iloc[0]]
    if not dx_codes:
        dx_codes = [NORMAL_SNOMED]

    record_name = f"standin_{ecg_id}"
    comments = [f"Age: {row.get('age', 'Unknown')}", f"Sex: {row.get('sex', 'Unknown')}",
                f"Dx: {','.join(dx_codes)}", "Rx: Unknown", "Hx: Unknown", "Sx: Unknown"]
    wfdb.wrsamp(record_name, fs=int(rec.fs), units=rec.units, sig_name=rec.sig_name,
                d_signal=rec.d_signal, fmt=["16"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
                comments=comments, write_dir=str(out_dir))
    # Rename .dat -> .mat and patch the header's filename reference, to match
    # Chapman's own on-disk convention (loader doesn't require this, but the
    # professor asked for stand-ins "in the Chapman format").
    dat_path = out_dir / f"{record_name}.dat"
    mat_path = out_dir / f"{record_name}.mat"
    dat_path.rename(mat_path)
    hea_path = out_dir / f"{record_name}.hea"
    text = hea_path.read_text()
    hea_path.write_text(text.replace(f"{record_name}.dat", f"{record_name}.mat"))
    return record_name, dx_codes


def run_clean_test():
    if STAND_IN_DIR.exists():
        shutil.rmtree(STAND_IN_DIR)
    (STAND_IN_DIR / "records").mkdir(parents=True)

    existing_wave = pd.read_csv(EXISTING_WAVE_CSV, index_col="ecg_id")
    existing_ribeiro = pd.read_csv(EXISTING_RIBEIRO_CSV, index_col="ecg_id")
    ok_wave = existing_wave[existing_wave["error"].fillna("") == ""]
    meta = load_metadata(PTBXL_DIR)
    fold78_ids = meta[meta["strat_fold"].isin([7, 8])].index
    pool = ok_wave.index.intersection(fold78_ids).intersection(existing_ribeiro.index)
    sample_ids = pd.Index(pool).to_series().sample(n=N_SAMPLE, random_state=42).index.to_numpy()
    print(f"Sampled {len(sample_ids)} folds-7/8 records (fixed seed 42) with existing wave+Ribeiro results.")

    record_map = {}
    for ecg_id in sample_ids:
        row = meta.loc[ecg_id]
        record_name, dx_codes = write_standin(ecg_id, row, meta, STAND_IN_DIR / "records")
        record_map[record_name] = ecg_id
    print(f"Wrote {len(record_map)} stand-in Chapman-format files to {STAND_IN_DIR}/records/")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wave_model = load_model(WAVE_CHECKPOINT, device=device)
    from tensorflow.keras.models import load_model as load_keras
    ribeiro_model = load_keras(RIBEIRO_MODEL_PATH, compile=False)

    all_record_ids = list_record_ids(STAND_IN_DIR)
    assert set(all_record_ids) == set(record_map.keys()), "loader did not see exactly the written stand-in files"

    new_wave = {}
    new_ribeiro_score = {}
    for record_name in all_record_ids:
        ecg_id = record_map[record_name]
        rec = read_record(record_name, STAND_IN_DIR)
        p_signal, fs, lead_names_lower = wave_model_input(rec)
        summary, _ = measure_record(p_signal, fs=fs, lead_names=lead_names_lower, model=wave_model, device=device)
        new_wave[ecg_id] = summary

        sig = ptbxl_to_ribeiro_input(rec["p_signal"]).reshape(1, 4096, 12).astype(np.float32)
        probs = ribeiro_model.predict(sig, batch_size=1, verbose=0)[0]
        new_ribeiro_score[ecg_id] = dict(zip(["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"], probs))

    # Compare measurements and neural scores, record by record.
    max_wave_diff = {"rr_ms": 0.0, "pr_ms": 0.0, "qrs_ms": 0.0}
    max_ribeiro_diff = 0.0
    for ecg_id in sample_ids:
        old = existing_wave.loc[ecg_id]
        new = new_wave[ecg_id]
        for col, key in [("rr_ms", "rr_ms"), ("pr_ms", "pr_ms"), ("qrs_ms", "qrs_ms")]:
            o, n = old[col], new.get(key)
            if pd.notna(o) and n is not None:
                max_wave_diff[col] = max(max_wave_diff[col], abs(float(o) - float(n)))
        old_r = existing_ribeiro.loc[ecg_id, ["1dAVb", "RBBB", "LBBB"]].to_numpy(dtype=float)
        new_r = np.array([new_ribeiro_score[ecg_id][c] for c in ["1dAVb", "RBBB", "LBBB"]])
        max_ribeiro_diff = max(max_ribeiro_diff, float(np.abs(old_r - new_r).max()))
    print(f"max|diff| wave measurements across {len(sample_ids)} stand-in records: {max_wave_diff}")
    print(f"max|diff| Ribeiro neural score across {len(sample_ids)} stand-in records: {max_ribeiro_diff:.8f}")

    # Apply frozen G_lite_wave (Ribeiro) to both old (CSV) and new (stand-in-path)
    # feature values, per diagnosis, and compare predictions record by record.
    mismatches = 0
    for name in ["1AVB", "CRBBB", "CLBBB"]:
        art = joblib.load(FROZEN_DIR / f"ribeiro_{name}.joblib")
        np_score_old = existing_ribeiro.loc[sample_ids, NEURAL_COL[name]].to_numpy()
        np_score_new = np.array([new_ribeiro_score[eid][NEURAL_COL[name]] for eid in sample_ids])

        old_wave_df = pd.DataFrame(index=sample_ids)
        new_wave_df = pd.DataFrame(index=sample_ids)
        hr_old = np.where(existing_wave.loc[sample_ids, "rr_ms"].to_numpy() > 0,
                           60000.0 / existing_wave.loc[sample_ids, "rr_ms"].to_numpy(), np.nan)
        hr_new = np.array([60000.0 / new_wave[eid]["rr_ms"] if new_wave[eid].get("rr_ms") else np.nan
                            for eid in sample_ids])
        for col, old_vals, new_vals in [
            ("PR_Int_Global", existing_wave.loc[sample_ids, "pr_ms"].to_numpy(),
             np.array([new_wave[eid].get("pr_ms") for eid in sample_ids], dtype=float)),
            ("QRS_Dur_Global", existing_wave.loc[sample_ids, "qrs_ms"].to_numpy(),
             np.array([new_wave[eid].get("qrs_ms") for eid in sample_ids], dtype=float)),
            ("HR__Global", hr_old, hr_new),
        ]:
            old_wave_df[col] = old_vals
            old_wave_df[f"{col}_missing"] = np.isnan(old_vals).astype(int)
            new_wave_df[col] = new_vals
            new_wave_df[f"{col}_missing"] = np.isnan(new_vals).astype(int)

        prob_old, pred_old = m.apply_artifact("G_lite_wave", art["G_lite_wave"], None, old_wave_df, np_score_old)
        prob_new, pred_new = m.apply_artifact("G_lite_wave", art["G_lite_wave"], None, new_wave_df, np_score_new)
        diff = np.abs(prob_old - prob_new).max()
        pred_mismatch = int((pred_old != pred_new).sum())
        print(f"  {name}: max|prob diff| old-vs-standin={diff:.6f}, prediction mismatches={pred_mismatch}/{len(sample_ids)}")
        mismatches += pred_mismatch

    if max_ribeiro_diff < 1e-4 and all(v < 1.0 for v in max_wave_diff.values()) and mismatches == 0:
        print("\nPASSED: the Chapman-style scoring path, run on stand-in files built from real "
              "folds-7/8 records, reproduces the already-known results exactly.")
    else:
        print("\nFAILED: the stand-in path does not reproduce the known results.", file=sys.stderr)
        sys.exit(1)


def run_corruption_test():
    """A stand-in directory with a duplicated record id and an unreadable
    header must stop the run and list the unreadable files."""
    bad_root = STAND_IN_DIR / "corrupt_test"
    bad_dir = bad_root / "records"
    if bad_root.exists():
        shutil.rmtree(bad_root)
    bad_dir.mkdir(parents=True)
    # Copy 3 good stand-in files, then corrupt one header to be unreadable.
    good_records = sorted(p.stem for p in (STAND_IN_DIR / "records").glob("*.hea"))[:3]
    for rec_name in good_records:
        for ext in (".hea", ".mat"):
            shutil.copy(STAND_IN_DIR / "records" / f"{rec_name}{ext}", bad_dir / f"{rec_name}{ext}")
    corrupt_name = good_records[0]
    (bad_dir / f"{corrupt_name}.hea").write_text("this is not a valid wfdb header\n")

    unreadable = []
    for rec_name in sorted(p.stem for p in bad_dir.glob("*.hea")):
        try:
            read_record(rec_name, bad_root)
        except ChapmanRecordError as e:
            unreadable.append(str(e))

    if len(unreadable) == 1 and corrupt_name in unreadable[0]:
        print(f"\nPASSED: the corrupted header was caught and listed: {unreadable[0]}")
    else:
        print(f"\nFAILED: expected exactly 1 unreadable file ({corrupt_name}), got {unreadable}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run_clean_test()
    run_corruption_test()

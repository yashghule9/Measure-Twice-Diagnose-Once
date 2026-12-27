"""File-reading test on 5 Chapman-Shaoxing/Ningbo records, before any label,
classifier or result is touched (final_test_plan.md's Chapman section,
"not yet executable" item). Checks only: units, lead order, sampling rate,
length, and that the signal is in the shape/units the wave model's
`measure_record()` expects - it does NOT read `#Dx`, does NOT call
`measure_record()` or any classifier, and computes no result.

Source (read-only, per CLAUDE.md): the 4,447-record set already inventoried
in Phase 0 at ECGenius-Ontology-CDSS/data/raw/physionet_test_set. 5 records
are copied into this repo's own data/raw/ (gitignored, same convention as
every other raw dataset here) - picked by a fixed seed, not by hand.
"""
from __future__ import annotations

import random
import shutil
import sys
from pathlib import Path

import wfdb

sys.path.insert(0, ".")
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER

SOURCE_DIR = Path(r"C:\Users\physi\ECGenius-Ontology-CDSS\data\raw\physionet_test_set")
DEST_DIR = Path("data/raw/chapman_sample")
N_SAMPLE = 5
TRAINED_FS = 500.0  # ecgenius-wp5's TRAINED_FS - what the wave model expects


def main():
    hea_files = sorted(p.stem for p in SOURCE_DIR.glob("*.hea"))
    print(f"source has {len(hea_files)} records")

    rng = random.Random(42)
    sample = sorted(rng.sample(hea_files, N_SAMPLE))
    print(f"sampled (seed 42): {sample}")

    DEST_DIR.mkdir(parents=True, exist_ok=True)
    for rec_id in sample:
        for ext in (".hea", ".mat"):
            shutil.copy(SOURCE_DIR / f"{rec_id}{ext}", DEST_DIR / f"{rec_id}{ext}")
    print(f"copied {N_SAMPLE} records' .hea/.mat into {DEST_DIR}/")

    all_ok = True
    for rec_id in sample:
        path = str(DEST_DIR / rec_id)
        rec = wfdb.rdrecord(path)
        checks = {
            "fs == 500": rec.fs == 500,
            "sig_len == 5000 (10s)": rec.sig_len == 5000,
            "n_sig == 12": rec.n_sig == 12,
            "lead order matches PTB-XL's": [s.upper() for s in rec.sig_name] == PTBXL_LEAD_ORDER,
            "units are mV": all(u == "mV" for u in rec.units),
            "gain is 1000/mV, baseline 0 (same convention as PTB-XL)":
                all(g == 1000.0 for g in rec.adc_gain) and all(b == 0 for b in rec.baseline),
            "p_signal shape is (5000, 12)": rec.p_signal.shape == (5000, 12),
            "fs already == TRAINED_FS, no resampling needed for the wave model": rec.fs == TRAINED_FS,
            "lead names lowercase-match the wave model's own convention":
                [s.lower() for s in rec.sig_name] == [s.lower() for s in PTBXL_LEAD_ORDER],
        }
        print(f"\n{rec_id}:")
        for desc, ok in checks.items():
            print(f"  [{'OK' if ok else 'FAIL'}] {desc}")
            all_ok = all_ok and ok

    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'} on {len(sample)} records.")
    print("No #Dx field was read. No classifier or measurement was run. No result was computed.")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

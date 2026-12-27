"""Test the Chapman loader (src/data/chapman_loader.py) on 5 records -
professor's fourth review, Part B, item 2, 2026-12-27.

Checks units, lead order, sampling rate, length (via read_record's own
validation, which raises ChapmanRecordError on any mismatch) and runs the
real wave model on wave_model_input() to confirm the loader's output is
actually accepted end-to-end, not just shaped correctly on paper. #Dx is
read and printed (loader-correctness check only - no scoring, no
classifier, no rule, and nothing here is used as a model *input*, so this
does not touch CLAUDE.md's no-label-leakage rule, which governs
prediction-time inputs).

Same fixed seed (42) as scripts/35_chapman_file_read_test.py, over the
full now-local data/raw/chapman/records/ (not a separate 5-record copy -
the full set is already present, see PAPER_NOTES.md 2026-12-27).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, ".")

import torch
from ecgenius.measure.pipeline import load_model, measure_record

from src.data.chapman_loader import (
    CHAPMAN_LEAD_ORDER, ChapmanRecordError, chapman_dir_default, list_record_ids,
    load_condition_names, read_record, wave_model_input,
)

CHECKPOINT = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt")
N_SAMPLE = 5


def main():
    chapman_dir = chapman_dir_default()
    record_ids = list_record_ids(chapman_dir)
    print(f"{chapman_dir} has {len(record_ids)} records")

    rng = random.Random(42)
    sample = sorted(rng.sample(record_ids, N_SAMPLE))
    print(f"sampled (seed 42): {sample}")

    condition_names = load_condition_names()
    print(f"condition names file: {len(condition_names)} acronyms")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_model(CHECKPOINT, device=device)

    all_ok = True
    for rec_id in sample:
        print(f"\n{rec_id}:")
        try:
            rec = read_record(rec_id)
        except ChapmanRecordError as e:
            print(f"  [FAIL] loader raised: {e}")
            all_ok = False
            continue

        print(f"  [OK] fs={rec['fs']}, sig_len={rec['sig_len']}, n_sig={rec['n_sig']}, "
              f"lead_order matches CHAPMAN_LEAD_ORDER (loader already enforced this)")
        print(f"  age={rec['age']}, sex={rec['sex']}, dx_codes={rec['dx_codes']}")
        known = [c for c in rec["dx_codes"] if c in set(condition_names["Snomed_CT"])]
        print(f"  {len(known)}/{len(rec['dx_codes'])} Dx codes found in condition-names file")

        p_signal, fs, lead_names_lower = wave_model_input(rec)
        try:
            summary, _beats = measure_record(p_signal, fs=fs, lead_names=lead_names_lower,
                                               model=model, device=device)
            rr_ok = summary.get("rr_ms") is not None and 300 < summary["rr_ms"] < 2500
            pr_ok = summary.get("pr_ms") is None or summary["pr_ms"] < 400
            qrs_ok = summary.get("qrs_ms") is None or summary["qrs_ms"] < 300
            plausible = rr_ok and pr_ok and qrs_ok
            print(f"  [OK] wave model ran: n_beats={summary.get('n_beats')}, rr_ms={summary.get('rr_ms')}, "
                  f"pr_ms={summary.get('pr_ms')}, qrs_ms={summary.get('qrs_ms')}  plausible={bool(plausible)}")
            if not plausible:
                all_ok = False
        except Exception as e:  # noqa: BLE001
            print(f"  [FAIL] wave model raised: {type(e).__name__}: {e}")
            all_ok = False

    print(f"\n{'ALL CHECKS PASSED' if all_ok else 'SOME CHECKS FAILED'} on {len(sample)} records.")
    print("No scoring, classifier or rule was run. Dx codes were read and printed for loader "
          "verification only (ground-truth check, not a model input).")
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()

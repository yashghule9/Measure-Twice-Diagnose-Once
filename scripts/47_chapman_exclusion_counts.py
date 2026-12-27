"""Counts, for the full Chapman-Shaoxing/Ningbo set, every exclusion
configs/chapman_exclusion_rules.yaml defines - fixed and committed before
this script was ever run (professor's fourth review, item 3). No model is
loaded: unreadable_file, wrong_shape, flat_or_invalid_lead and
exact_duplicate_signal are all decided from read_record()'s own checks
plus the two signal-content checks below, none of which need the wave
model, Ribeiro or the ResNet. (scripts/46_chapman_measure_and_predict.py
re-applies the identical two signal-content checks per record during the
real measure-and-predict run; this script exists only to report the
counts up front, separately from that longer run, per item 3's "without
looking at results" - these counts are not a result, they are decided
before any score is computed.)
"""
from __future__ import annotations

import hashlib
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

import numpy as np

from src.data.chapman_loader import ChapmanRecordError, chapman_dir_default, list_record_ids, read_record

MAX_PHYSICAL_MV = 20.0


def signal_exclusion(rec: dict) -> "tuple[str, str] | None":
    p = rec["p_signal"]
    if not np.isfinite(p).all():
        bad = [rec["sig_name"][i] for i in range(p.shape[1]) if not np.isfinite(p[:, i]).all()]
        return "flat_or_invalid_lead", f"nan_or_inf in leads {bad}"
    flat = [rec["sig_name"][i] for i in range(p.shape[1]) if p[:, i].max() == p[:, i].min()]
    if flat:
        return "flat_or_invalid_lead", f"flat (zero range) in leads {flat}"
    if np.abs(p).max() > MAX_PHYSICAL_MV:
        return "flat_or_invalid_lead", f"out_of_range |value| > {MAX_PHYSICAL_MV} mV"
    return None


def main():
    chapman_dir = chapman_dir_default()
    record_ids = list_record_ids(chapman_dir)
    print(f"{chapman_dir}: {len(record_ids)} records")

    reasons = Counter()
    detail_lists: dict = {}
    seen_hashes: dict = {}  # sha256 -> first record_id that had it
    n_included = 0

    for rid in record_ids:
        try:
            rec = read_record(rid, chapman_dir)
        except ChapmanRecordError as e:
            msg = str(e)
            reason = "unreadable_file"
            if any(tok in msg for tok in ("fs=", "sig_len=", "n_sig=", "lead order",
                                           "units are not all", "gain/baseline")):
                reason = "wrong_shape"
            reasons[reason] += 1
            detail_lists.setdefault(reason, []).append((rid, msg))
            continue

        exc = signal_exclusion(rec)
        if exc:
            reasons[exc[0]] += 1
            detail_lists.setdefault(exc[0], []).append((rid, exc[1]))
            continue

        sig_hash = hashlib.sha256(rec["p_signal"].tobytes()).hexdigest()
        if sig_hash in seen_hashes:
            reasons["exact_duplicate_signal"] += 1
            detail_lists.setdefault("exact_duplicate_signal", []).append(
                (rid, f"duplicate of {seen_hashes[sig_hash]}"))
            continue
        seen_hashes[sig_hash] = rid
        n_included += 1

    total = len(record_ids)
    print(f"\ntotal={total}")
    print(f"included={n_included} ({100*n_included/total:.2f}%)")
    for reason, count in reasons.items():
        print(f"excluded[{reason}]={count} ({100*count/total:.2f}%)")
    print(f"total excluded={total - n_included} ({100*(total-n_included)/total:.2f}%)")

    out = Path("results/47_chapman_exclusion_counts.txt")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        f.write(f"{chapman_dir}: {total} records\n")
        f.write(f"included={n_included} ({100*n_included/total:.2f}%)\n")
        for reason, count in reasons.items():
            f.write(f"excluded[{reason}]={count} ({100*count/total:.2f}%)\n")
        f.write(f"total excluded={total - n_included} ({100*(total-n_included)/total:.2f}%)\n\n")
        for reason, items in detail_lists.items():
            f.write(f"\n--- {reason} ({len(items)}) ---\n")
            for rid, detail in items:
                f.write(f"{rid}: {detail}\n")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()

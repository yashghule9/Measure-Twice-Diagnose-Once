"""Run the (unretrained) Ribeiro model on an explicit list of folds, with
patient-wise fold locking enforced the same way as scripts/10. This is the
not-yet-written extension final_test_plan.md's freeze package flagged:
generating fold 10 predictions for the first time, and fold 9's again (as
a reproducibility check), without ever changing the model or the signal
conversion.

    python scripts/32_predict_ribeiro_folds.py --reproduce-test --n 50
        Runs on 50 folds-1-8 records (already unlocked) and diffs the
        output against results/10_ribeiro_predictions_folds1to9.csv's
        already-saved values for those same ecg_ids. Software test only.

    python scripts/32_predict_ribeiro_folds.py --folds 9,10 --allow-fold9 --allow-fold10
        The real run - NOT executed by this session; folds 9/10 stay
        locked until Parth says GO. Writes
        results/32_ribeiro_predictions_folds9to10.csv.
"""
import argparse
import sys
import numpy as np
import pandas as pd
import wfdb

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata
from src.data.folds import filter_folds
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input, PTBXL_LEAD_ORDER

PTBXL_DIR = "data/raw/ptbxl"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
EXISTING_CSV = "results/10_ribeiro_predictions_folds1to9.csv"


def predict_ids(meta, ids, model_path=MODEL_PATH):
    from tensorflow.keras.models import load_model
    model = load_model(model_path, compile=False)
    sigs = np.zeros((len(ids), 4096, 12), dtype=np.float32)
    errors = [""] * len(ids)
    for i, ecg_id in enumerate(ids):
        try:
            row = meta.loc[ecg_id]
            rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
            assert rec.units[0].lower() == "mv"
            assert rec.sig_name == PTBXL_LEAD_ORDER
            sigs[i] = ptbxl_to_ribeiro_input(rec.p_signal)
        except Exception as e:  # noqa: BLE001
            errors[i] = f"{type(e).__name__}: {e}"
    probs = model.predict(sigs, batch_size=32, verbose=0)
    return probs, errors


def reproduce_test(n):
    existing = pd.read_csv(EXISTING_CSV, index_col="ecg_id")
    meta = load_metadata(PTBXL_DIR)
    sample_ids = existing.sample(n=n, random_state=42).index.to_numpy()
    print(f"Reproducing {n} already-predicted folds-1-9 records (fixed seed 42 sample)...")
    probs, errors = predict_ids(meta, sample_ids)
    max_abs_diff = 0.0
    n_bad = 0
    for i, ecg_id in enumerate(sample_ids):
        if errors[i]:
            print(f"  {ecg_id}: ERROR {errors[i]}")
            n_bad += 1
            continue
        old = existing.loc[ecg_id, CLASSES].to_numpy(dtype=float)
        new = probs[i]
        diff = np.abs(old - new).max()
        max_abs_diff = max(max_abs_diff, diff)
        if diff > 1e-4:
            print(f"  {ecg_id}: MISMATCH max|diff|={diff:.6f} old={old} new={new}")
            n_bad += 1
    print(f"max|diff| across {n} records: {max_abs_diff:.8f}; mismatches (>1e-4): {n_bad}/{n}")
    if n_bad == 0:
        print("REPRODUCTION PASSED: script 32 reproduces script 10's already-saved predictions.")
    else:
        print("REPRODUCTION FAILED - do not use this script for the real run until fixed.", file=sys.stderr)
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce-test", action="store_true")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--folds", default="")
    ap.add_argument("--allow-fold9", action="store_true")
    ap.add_argument("--allow-fold10", action="store_true")
    args = ap.parse_args()

    if args.reproduce_test:
        reproduce_test(args.n)
        return

    folds = [int(x) for x in args.folds.split(",") if x]
    if not folds:
        print("Pass --folds or --reproduce-test.", file=sys.stderr)
        sys.exit(1)
    meta = load_metadata(PTBXL_DIR)
    sub = filter_folds(meta, folds, allow_fold9=args.allow_fold9, allow_fold10=args.allow_fold10)
    print(f"folds {folds}: {len(sub)} records")
    probs, errors = predict_ids(meta, sub.index.to_numpy())
    out = pd.DataFrame(probs, index=sub.index, columns=CLASSES)
    out.insert(0, "strat_fold", sub["strat_fold"].to_numpy())
    out["error"] = errors
    tag = "".join(str(f) for f in sorted(folds))
    out_path = f"results/32_ribeiro_predictions_folds{tag}.csv"
    out.to_csv(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

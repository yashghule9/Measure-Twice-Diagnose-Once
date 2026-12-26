"""Run the (unretrained) Ribeiro model on PTB-XL folds 1-9, using the
settled conversion (src/neural/ribeiro_convert.py). Fold 9 predictions are
saved but NOT scored here - scoring happens in a later script, once, per
the pilot-fold discipline. Fold 10 is never requested (filter_folds raises
if it were)."""
import sys
import numpy as np
import pandas as pd
import wfdb
from tensorflow.keras.models import load_model

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata
from src.data.folds import filter_folds, ALL_UNLOCKED_FOLDS
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input, PTBXL_LEAD_ORDER

PTBXL_DIR = "data/raw/ptbxl"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
OUT_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
CHUNK = 1000


def main():
    print("Loading model...")
    model = load_model(MODEL_PATH, compile=False)
    meta = load_metadata(PTBXL_DIR)
    meta19 = filter_folds(meta, folds=list(ALL_UNLOCKED_FOLDS))  # 1-9, fold 10 never requested
    print(f"folds 1-9: {len(meta19)} records")

    ids = meta19.index.to_numpy()
    n_done = 0
    if __import__("os").path.exists(OUT_CSV):
        with open(OUT_CSV) as f:
            n_done = max(sum(1 for _ in f) - 1, 0)
    print(f"resuming after {n_done} rows" if n_done else "starting fresh")

    mode = "a" if n_done else "w"
    with open(OUT_CSV, mode, newline="") as f:
        if n_done == 0:
            f.write("ecg_id,strat_fold," + ",".join(CLASSES) + ",error\n")
        for start in range(n_done, len(ids), CHUNK):
            batch_ids = ids[start:start + CHUNK]
            sigs = np.zeros((len(batch_ids), 4096, 12), dtype=np.float32)
            errors = [""] * len(batch_ids)
            for i, ecg_id in enumerate(batch_ids):
                try:
                    row = meta19.loc[ecg_id]
                    rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
                    assert rec.units[0].lower() == "mv"
                    assert rec.sig_name == PTBXL_LEAD_ORDER
                    sigs[i] = ptbxl_to_ribeiro_input(rec.p_signal)
                except Exception as e:  # noqa: BLE001
                    errors[i] = f"{type(e).__name__}: {e}"
            probs = model.predict(sigs, batch_size=32, verbose=0)
            for i, ecg_id in enumerate(batch_ids):
                fold = int(meta19.loc[ecg_id, "strat_fold"])
                vals = ",".join(f"{p:.6f}" for p in probs[i])
                f.write(f"{ecg_id},{fold},{vals},{errors[i]}\n")
            f.flush()
            print(f"{start + len(batch_ids)}/{len(ids)}", flush=True)

    print(f"done, wrote {OUT_CSV}")


if __name__ == "__main__":
    main()

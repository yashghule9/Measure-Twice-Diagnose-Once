"""Scale factor sweep: 1.0, 1.5, 2.05, 3.0, 5.0. "2.05" is an empirically
fitted multiplier, not a claimed physical unit - framed that way throughout.
Converts each folds-1-8 record ONCE (unscaled), then multiplies by each
factor for a separate model.predict call, to avoid repeating the expensive
WFDB-read + resample step 5 times."""
import json
import sys
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from tensorflow.keras.models import load_model

sys.path.insert(0, ".")
import wfdb
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import filter_folds, TRAIN_FOLDS
from src.neural.ribeiro_convert import PTBXL_TO_RIBEIRO_PERM, RIBEIRO_PAD_SAMPLES
from scipy.signal import resample_poly

PTBXL_DIR = "data/raw/ptbxl"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
SCP_FOR_CLASS = {"1dAVb": "1AVB", "RBBB": "CRBBB", "LBBB": "CLBBB",
                  "SB": "SBRAD", "AF": "AFIB", "ST": "STACH"}
FACTORS = [1.0, 1.5, 2.05, 3.0, 5.0]
CHUNK = 1000


def unscaled_convert(sig_500hz_mv):
    resampled = resample_poly(sig_500hz_mv, up=4, down=5, axis=0)
    padded = np.pad(resampled, ((RIBEIRO_PAD_SAMPLES, RIBEIRO_PAD_SAMPLES), (0, 0)))
    return padded[:, PTBXL_TO_RIBEIRO_PERM].astype(np.float32)


def main():
    print("Loading model...")
    model = load_model(MODEL_PATH, compile=False)
    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    n = len(meta18)
    print(f"folds 1-8: {n} records")

    labels = {cls: positive_label(meta18, scp).to_numpy() for cls, scp in SCP_FOR_CLASS.items()}

    probs_per_factor = {f: np.zeros((n, len(CLASSES)), dtype=np.float32) for f in FACTORS}
    ids = meta18.index.to_numpy()
    pos = 0
    for start in range(0, n, CHUNK):
        batch_ids = ids[start:start + CHUNK]
        base = np.zeros((len(batch_ids), 4096, 12), dtype=np.float32)
        for i, ecg_id in enumerate(batch_ids):
            row = meta18.loc[ecg_id]
            rec = wfdb.rdrecord(f"{PTBXL_DIR}/{row['filename_hr']}")
            base[i] = unscaled_convert(rec.p_signal)
        for f in FACTORS:
            p = model.predict(base * f, batch_size=32, verbose=0)
            probs_per_factor[f][pos:pos + len(batch_ids)] = p
        pos += len(batch_ids)
        print(f"{pos}/{n}", flush=True)

    report = {}
    for f in FACTORS:
        report[str(f)] = {}
        for i, cls in enumerate(CLASSES):
            y = labels[cls]
            p = probs_per_factor[f][:, i]
            if 0 < y.sum() < len(y):
                auroc = float(roc_auc_score(y, p))
                auprc = float(average_precision_score(y, p))
            else:
                auroc = auprc = None
            report[str(f)][cls] = {"auroc": auroc, "auprc": auprc}
        print(f"factor={f}: {report[str(f)]}")

    with open("results/14_scale_sweep.json", "w") as fp:
        json.dump(report, fp, indent=2)
    print("Wrote results/14_scale_sweep.json")


if __name__ == "__main__":
    main()

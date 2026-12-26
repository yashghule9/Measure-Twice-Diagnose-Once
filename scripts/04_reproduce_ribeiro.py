"""Reproduce Ribeiro et al. 2020 Table 2 on the 827-ECG CODE-test set.

Tests both candidate signal scales (the hdf5 is already documented as "1e-4V,
multiply by 1000 to get V" — but since the model's own README repeats that same
line as the required INPUT scale, scale=1.0 i.e. feed the raw hdf5 values
unchanged is the literal instruction. We test both to be sure).

Threshold: the paper (Table 2 of the Supplementary) and the repo's
generate_figures/performance evaluation use the threshold that maximizes the
F1 score per class on this same test set, matching dnn.csv's own description
("threshold is set in such way it maximizes the F1 score"). We reproduce this
by sweeping a 0-1 threshold grid per class, as the repo's own
`generate_figures.py` does, rather than fixing an arbitrary 0.5.
"""
import json
import numpy as np
import h5py
import pandas as pd
from tensorflow.keras.models import load_model

CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]

DATA_DIR = "data/raw/code_test_extracted/data"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"


def load_data():
    with h5py.File(f"{DATA_DIR}/ecg_tracings.hdf5", "r") as f:
        x = np.array(f["tracings"])
    gold = pd.read_csv(f"{DATA_DIR}/annotations/gold_standard.csv")
    y = gold[CLASSES].values.astype(int)
    return x, y


def metrics_for_threshold(y_true, y_prob, thresh):
    y_pred = (y_prob >= thresh).astype(int)
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))
    tn = np.sum((y_pred == 0) & (y_true == 0))
    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else float("nan")
    return precision, recall, specificity, f1


def evaluate(y_true, y_prob):
    rows = []
    grid = np.linspace(0.0, 1.0, 201)
    for i, cls in enumerate(CLASSES):
        best_f1, best_t, best_row = -1, None, None
        for t in grid:
            p, r, s, f1 = metrics_for_threshold(y_true[:, i], y_prob[:, i], t)
            if f1 > best_f1:
                best_f1, best_t, best_row = f1, t, (p, r, s, f1)
        rows.append({"class": cls, "threshold": round(float(best_t), 3),
                      "precision": best_row[0], "recall": best_row[1],
                      "specificity": best_row[2], "f1": best_row[3]})
    return rows


PUBLISHED = {
    "1dAVb": dict(precision=0.867, recall=0.929, specificity=0.995, f1=0.897),
    "RBBB": dict(precision=0.895, recall=1.000, specificity=0.994, f1=0.944),
    "LBBB": dict(precision=1.000, recall=1.000, specificity=1.000, f1=1.000),
    "SB": dict(precision=0.833, recall=0.938, specificity=0.996, f1=0.882),
    "AF": dict(precision=1.000, recall=0.769, specificity=1.000, f1=0.870),
    "ST": dict(precision=0.947, recall=0.973, specificity=0.997, f1=0.960),
}


def main():
    print("Loading model...")
    model = load_model(MODEL_PATH, compile=False)
    x, y = load_data()
    print(f"Loaded {x.shape[0]} tracings, shape {x.shape}, dtype {x.dtype}")
    print(f"Raw value range: min={x.min():.6f} max={x.max():.6f}")

    results = {}
    for scale_name, scale_factor in [("raw_as_is_scale1", 1.0), ("multiply_by_1000", 1000.0)]:
        x_scaled = x * scale_factor
        print(f"\n--- Testing scale: {scale_name} (x * {scale_factor}) ---")
        print(f"  Scaled range: min={x_scaled.min():.4f} max={x_scaled.max():.4f}")
        y_prob = model.predict(x_scaled, batch_size=32, verbose=0)
        rows = evaluate(y, y_prob)
        results[scale_name] = rows
        for r in rows:
            pub = PUBLISHED[r["class"]]
            print(f"  {r['class']:6s} thr={r['threshold']:.3f}  "
                  f"P={r['precision']:.3f}(pub {pub['precision']:.3f})  "
                  f"R={r['recall']:.3f}(pub {pub['recall']:.3f})  "
                  f"Spec={r['specificity']:.3f}(pub {pub['specificity']:.3f})  "
                  f"F1={r['f1']:.3f}(pub {pub['f1']:.3f})")

    with open("results/04_ribeiro_reproduction.json", "w") as f:
        json.dump({"results": results, "published": PUBLISHED}, f, indent=2)
    print("\nWrote results/04_ribeiro_reproduction.json")


if __name__ == "__main__":
    main()

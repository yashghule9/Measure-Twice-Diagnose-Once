"""Explain the F1 gap between our reproduction (reports/05) and published
Table 2, per Parth's point: picking the best-F1 threshold on the test set
cannot give a LOWER F1 than the authors got on identical predictions. So if
we're lower on some classes, our probabilities must differ from theirs, not
just our threshold choice. Check this directly against dnn.csv.
"""
import json
import numpy as np
import pandas as pd
import h5py
from tensorflow.keras.models import load_model

CLASSES = ["1dAVb", "RBBB", "LBBB", "SB", "AF", "ST"]
DATA_DIR = "data/raw/code_test_extracted/data"
MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"


def main():
    model = load_model(MODEL_PATH, compile=False)
    with h5py.File(f"{DATA_DIR}/ecg_tracings.hdf5", "r") as f:
        x = np.array(f["tracings"])
    our_probs = model.predict(x, batch_size=32, verbose=0)

    dnn = pd.read_csv(f"{DATA_DIR}/annotations/dnn.csv")[CLASSES].values
    gold = pd.read_csv(f"{DATA_DIR}/annotations/gold_standard.csv")[CLASSES].values

    report = {}
    for i, cls in enumerate(CLASSES):
        p = our_probs[:, i]
        d = dnn[:, i]

        # 1) Is there ANY threshold on our probabilities that reproduces
        #    dnn.csv's binary calls exactly? If dnn-positive cases all have
        #    strictly higher probability than all dnn-negative cases, yes.
        pos_probs = p[d == 1]
        neg_probs = p[d == 0]
        if len(pos_probs) and len(neg_probs):
            separable = bool(pos_probs.min() > neg_probs.max())
            min_pos, max_neg = float(pos_probs.min()), float(neg_probs.max())
        else:
            separable, min_pos, max_neg = None, None, None

        # 2) Best-F1 threshold on our probs, scored against GOLD (same as
        #    reports/05), vs best achievable against dnn.csv's own calls
        #    interpreted as "ground truth" (upper bound if probs were
        #    identical to the authors').
        grid = np.linspace(0, 1, 2001)
        best_f1_vs_gold, best_t = -1, None
        for t in grid:
            pred = (p >= t).astype(int)
            yt = gold[:, i]
            tp = np.sum((pred == 1) & (yt == 1)); fp = np.sum((pred == 1) & (yt == 0))
            fn = np.sum((pred == 0) & (yt == 1))
            f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else -1
            if f1 > best_f1_vs_gold:
                best_f1_vs_gold, best_t = f1, t

        # 3) direct row-by-row disagreement between dnn.csv and our best-F1 prediction
        our_pred_at_best_t = (p >= best_t).astype(int)
        n_disagree = int(np.sum(our_pred_at_best_t != d))

        report[cls] = {
            "n_disagree_with_dnn_csv": n_disagree,
            "n_total": len(d),
            "probabilities_separable_by_some_threshold": separable,
            "min_prob_among_dnn_positive": min_pos,
            "max_prob_among_dnn_negative": max_neg,
            "our_best_f1_vs_gold": best_f1_vs_gold,
            "our_best_threshold": float(best_t),
        }
        print(f"{cls:6s} disagree_with_dnn={n_disagree:3d}/{len(d)}  "
              f"separable={separable}  best_f1_vs_gold={best_f1_vs_gold:.4f} @t={best_t:.4f}")
        if separable is False:
            print(f"         min_pos_prob={min_pos:.4f}  max_neg_prob={max_neg:.4f}  "
                  f"(overlap -> our probabilities genuinely differ from the authors')")

    with open("results/08_gap_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote results/08_gap_check.json")


if __name__ == "__main__":
    main()

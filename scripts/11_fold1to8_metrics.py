"""Score the (already-settled) Ribeiro-model predictions on PTB-XL folds 1-8
only, for 1AVB, CLBBB, CRBBB - plus a separate look at how the model's RBBB
output behaves on incomplete RBBB (IRBBB), which the model was never built
to recognize as its own class (reports/04's inference, checked here)."""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"

CLASS_TO_COL = {"1dAVb": "1AVB", "RBBB": "CRBBB", "LBBB": "CLBBB"}


def best_f1_threshold(y_true, y_prob):
    grid = np.linspace(0, 1, 2001)
    best_f1, best_t = -1, 0.5
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1)); fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else -1
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_f1, best_t


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    assert preds8["error"].fillna("").eq("").all(), "unexpected prediction errors on folds 1-8"
    print(f"folds 1-8 predictions: {len(preds8)}")

    meta = load_metadata(PTBXL_DIR)
    meta8 = meta.loc[preds8.index]

    report = {}
    for model_cls, scp_code in CLASS_TO_COL.items():
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        p = preds8[model_cls].to_numpy()
        n_pos = int(y.sum())
        auroc = float(roc_auc_score(y, p)) if 0 < n_pos < len(y) else None
        auprc = float(average_precision_score(y, p)) if 0 < n_pos < len(y) else None
        f1, t = best_f1_threshold(y, p)
        report[f"{model_cls}_vs_{scp_code}"] = {
            "n_positives": n_pos, "n_total": len(y),
            "auroc": auroc, "auprc": auprc,
            "best_f1": float(f1), "best_threshold": float(t),
        }
        print(f"{model_cls} vs {scp_code}: n_pos={n_pos}/{len(y)} AUROC={auroc:.4f} "
              f"AUPRC={auprc:.4f} F1={f1:.4f} @t={t:.3f}")

    # RBBB output vs IRBBB (incomplete) - the model was never built to separate
    # complete/incomplete block; check how its RBBB probability behaves on
    # IRBBB-only cases (no CRBBB) vs CRBBB-only cases vs neither.
    is_crbbb = positive_label(meta8, "CRBBB").to_numpy()
    is_irbbb = positive_label(meta8, "IRBBB").to_numpy()
    rbbb_prob = preds8["RBBB"].to_numpy()

    irbbb_only = is_irbbb & ~is_crbbb
    crbbb_only = is_crbbb & ~is_irbbb
    neither = ~is_crbbb & ~is_irbbb
    both = is_crbbb & is_irbbb

    crbbb_f1, crbbb_t = best_f1_threshold(is_crbbb.astype(int), rbbb_prob)

    rbbb_vs_irbbb = {
        "n_irbbb_only": int(irbbb_only.sum()),
        "n_crbbb_only": int(crbbb_only.sum()),
        "n_neither": int(neither.sum()),
        "n_both_crbbb_and_irbbb": int(both.sum()),
        "mean_rbbb_prob_irbbb_only": float(rbbb_prob[irbbb_only].mean()) if irbbb_only.sum() else None,
        "mean_rbbb_prob_crbbb_only": float(rbbb_prob[crbbb_only].mean()) if crbbb_only.sum() else None,
        "mean_rbbb_prob_neither": float(rbbb_prob[neither].mean()) if neither.sum() else None,
        "crbbb_chosen_threshold": float(crbbb_t),
        "pct_irbbb_only_above_crbbb_threshold": float((rbbb_prob[irbbb_only] >= crbbb_t).mean() * 100) if irbbb_only.sum() else None,
        "pct_crbbb_only_above_crbbb_threshold": float((rbbb_prob[crbbb_only] >= crbbb_t).mean() * 100) if crbbb_only.sum() else None,
        "pct_neither_above_crbbb_threshold": float((rbbb_prob[neither] >= crbbb_t).mean() * 100) if neither.sum() else None,
    }
    report["RBBB_output_vs_IRBBB"] = rbbb_vs_irbbb
    print("\nRBBB output vs IRBBB:")
    for k, v in rbbb_vs_irbbb.items():
        print(f"  {k}: {v}")

    with open("results/11_fold1to8_metrics.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote results/11_fold1to8_metrics.json")


if __name__ == "__main__":
    main()

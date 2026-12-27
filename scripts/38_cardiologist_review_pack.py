"""Cardiologist review pack, item 3 of the professor's review. Folds 1-8
only. Selects cases (fixed seed, not by hand) by G's own leave-one-fold-out
prediction vs the original PTB-XL label, renders each as a 12-lead image
with no label/prediction/measurement shown, and writes a blank answer form.
The answer key (ecg_id, diagnosis, category, true label, model prediction,
measured PR/QRS) is written to a SEPARATE file, never shown to the reviewer.

  1AVB: 10 true positives, 10 false positives, 10 false negatives, and 10
        unlabelled+unflagged records with measured PR > 200ms.
  CRBBB / CLBBB: 5 true positives, 5 false positives, 5 false negatives each.

Also reports how many of the selected records PTB-XL's own
`validated_by_human` field marks as human-validated.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER, load_metadata, positive_label
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
CACHE = Path("data/cache/ptbxl_folds1to8_int16.npy")
IDS = Path("data/cache/ptbxl_folds1to8_ecg_ids.npy")
OUT_DIR = Path("results/38_cardiologist_review")
IMG_DIR = OUT_DIR / "images"

DIAGNOSES = [("1dAVb", "1AVB", "1AVB", 10), ("RBBB", "CRBBB", "CRBBB", 5), ("LBBB", "CLBBB", "CLBBB", 5)]
G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
          "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]


def best_f1_threshold(y_true, y_prob):
    grid = np.linspace(y_prob.min(), y_prob.max(), 501) if y_prob.max() > y_prob.min() else np.array([0.5])
    best_f1, best_t = -1, 0.5
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1)); fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else -1
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def lr_pipeline_factory():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])


def fit_lr_oof_nested(X, y, groups):
    folds = np.unique(groups)
    oof_prob = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    for k in folds:
        test_mask = groups == k; train_mask = ~test_mask
        X_train, y_train, g_train = X[train_mask], y[train_mask], groups[train_mask]
        X_test = X[test_mask]
        inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))
        inner_oof_prob = cross_val_predict(lr_pipeline_factory(), X_train, y_train, cv=inner_cv,
                                            groups=g_train, method="predict_proba", n_jobs=1)[:, 1]
        threshold = best_f1_threshold(y_train, inner_oof_prob)
        model = lr_pipeline_factory(); model.fit(X_train, y_train)
        test_prob = model.predict_proba(X_test)[:, 1]
        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred


def build_matrix(df, neural_prob, cols):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(df[col].to_numpy(), nan=0.0)
        missing = df[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def plot_12_lead(signal_mv, out_path):
    fig, axes = plt.subplots(12, 1, figsize=(11, 14), sharex=True)
    t = np.arange(signal_mv.shape[1]) / 500.0
    for i, lead in enumerate(PTBXL_LEAD_ORDER):
        ax = axes[i]
        ax.plot(t, signal_mv[i], lw=0.6, color="black")
        ax.set_ylabel(lead, rotation=0, labelpad=20, fontsize=9, ha="right", va="center")
        ax.set_yticks([])
        ax.grid(True, which="major", axis="x", color="lightcoral", lw=0.3, alpha=0.5)
        ax.margins(x=0)
    axes[-1].set_xlabel("seconds")
    fig.suptitle("12-lead ECG")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")
    groups = preds8["strat_fold"].to_numpy()

    all_cols = G_COLS
    cols = {}
    for col in all_cols:
        vals = unig_full[col].reindex(preds8.index).to_numpy() if col in unig_full.columns else np.full(len(preds8), np.nan)
        cols[col] = vals
        cols[f"{col}_missing"] = np.isnan(vals).astype(int)
    unig8 = pd.DataFrame(cols, index=preds8.index)

    cache_ids = np.load(IDS)
    id_to_row = {int(ecg_id): i for i, ecg_id in enumerate(cache_ids)}
    signal_cache = np.load(CACHE, mmap_mode="r")

    rng = random.Random(42)
    selections = []  # list of dicts: ecg_id, diagnosis, category

    for model_cls, scp_code, name, k_each in DIAGNOSES:
        print(f"=== {name}: fitting G (Ribeiro, folds 1-8) ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()
        X_g = build_matrix(unig8, neural_prob, G_COLS)
        g_prob, g_pred = fit_lr_oof_nested(X_g, y, groups)

        ecg_ids = preds8.index.to_numpy()
        ecg_to_i = {int(v): i for i, v in enumerate(ecg_ids)}
        tp_pool = ecg_ids[(y == 1) & (g_pred == 1)]
        fp_pool = ecg_ids[(y == 0) & (g_pred == 1)]
        fn_pool = ecg_ids[(y == 1) & (g_pred == 0)]

        for pool, cat in [(tp_pool, "true_positive"), (fp_pool, "false_positive"), (fn_pool, "false_negative")]:
            pool_list = sorted(pool.tolist())
            pick = rng.sample(pool_list, min(k_each, len(pool_list)))
            for ecg_id in pick:
                i = ecg_to_i[ecg_id]
                selections.append({"ecg_id": int(ecg_id), "diagnosis": name, "category": cat,
                                    "true_label": int(y[i]), "model_pred": int(g_pred[i]), "model_prob": float(g_prob[i])})
            print(f"  {name} {cat}: pool={len(pool_list)}, picked={len(pick)}", flush=True)

        if name == "1AVB":
            pr_vals = unig8["PR_Int_Global"].to_numpy()
            pr_missing = unig8["PR_Int_Global_missing"].to_numpy().astype(bool)
            unflagged_pool = ecg_ids[(y == 0) & (g_pred == 0) & (~pr_missing) & (pr_vals > 200)]
            pool_list = sorted(unflagged_pool.tolist())
            pick = rng.sample(pool_list, min(k_each, len(pool_list)))
            for ecg_id in pick:
                i = ecg_to_i[ecg_id]
                selections.append({"ecg_id": int(ecg_id), "diagnosis": name, "category": "unlabelled_unflagged_PR_over_200ms",
                                    "true_label": int(y[i]), "model_pred": int(g_pred[i]), "model_prob": float(g_prob[i]),
                                    "measured_PR_ms": float(pr_vals[i])})
            print(f"  1AVB unlabelled_unflagged_PR>200ms: pool={len(pool_list)}, picked={len(pick)}", flush=True)

    # shuffle the combined pool so the reviewer sees no grouping by diagnosis/category
    rng2 = random.Random(42)
    order = list(range(len(selections)))
    rng2.shuffle(order)
    shuffled = [selections[i] for i in order]

    validated_count = 0
    answer_key = []
    form_rows = []
    for review_num, sel in enumerate(shuffled, start=1):
        review_id = f"review_{review_num:03d}"
        ecg_id = sel["ecg_id"]
        row_idx = id_to_row[ecg_id]
        signal_mv = signal_cache[row_idx].astype(np.float32) / 1000.0
        plot_12_lead(signal_mv, IMG_DIR / f"{review_id}.png")

        validated = bool(meta8.loc[ecg_id, "validated_by_human"])
        validated_count += int(validated)

        answer_key.append({"review_id": review_id, **sel, "validated_by_human": validated})
        form_rows.append({"review_id": review_id, "diagnosis_present (present/absent/unsure)": "",
                           "PR_estimate_ms": "", "comment": ""})
        if review_num % 20 == 0:
            print(f"  rendered {review_num}/{len(shuffled)}", flush=True)

    pd.DataFrame(form_rows).to_csv(OUT_DIR / "answer_form.csv", index=False)
    with open(OUT_DIR / "ANSWER_KEY_do_not_share.json", "w") as f:
        json.dump(answer_key, f, indent=2)

    summary = {
        "n_records": len(shuffled),
        "n_human_validated": validated_count,
        "pct_human_validated": round(100 * validated_count / len(shuffled), 1) if shuffled else None,
        "counts_by_diagnosis_category": {},
    }
    for sel in selections:
        key = f"{sel['diagnosis']}_{sel['category']}"
        summary["counts_by_diagnosis_category"][key] = summary["counts_by_diagnosis_category"].get(key, 0) + 1
    with open(OUT_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nWrote {len(shuffled)} images to {IMG_DIR}/")
    print(f"Answer form: {OUT_DIR / 'answer_form.csv'}")
    print(f"Answer key (NOT for the reviewer): {OUT_DIR / 'ANSWER_KEY_do_not_share.json'}")
    print(f"{validated_count}/{len(shuffled)} ({summary['pct_human_validated']}%) of selected records are "
          f"PTB-XL 'validated_by_human' = True.")


if __name__ == "__main__":
    main()

"""Chapman readiness check, folds 1-8 only. Does NOT touch Chapman data.

Three questions (Parth's item 3):
  (a) Which of G's 9 raw measurements can the wave model (WP5) produce?
  (b)/(c) Fit G-lite (PR, QRS, HR) on Uni-G values; does the gain over A0
      survive when scored at test time with the wave model's PR/QRS/HR
      instead? (V1/V6 amplitudes are not produced by the wave model at all,
      so full G cannot be tested this way - only G-lite can.)
  (d) Why is SBRAD's RR disagreement the largest in reports/03's table
      (MAE 47.4 ms) - check for beat-miscounting via n_beats.

Reads only the Uni-G columns actually needed (usecols), never the full
748-column file, so this can run safely alongside GPU training.
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS

np.random.seed(42)

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"
UNIG_CSV = "data/raw/ptbxlplus/features/unig_features.csv"
WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
N_BOOTSTRAP = 1000
OUT_JSON = "results/24_chapman_readiness.json"

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
          "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
GLITE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]
UNIG_USECOLS = ["ecg_id"] + sorted(set(G_COLS) | {"RR_Mean_Global"})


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


def confusion_counts(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1))); fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1))); tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return dict(F1=f1, sensitivity=sensitivity, precision=precision)


def fixed_broken(a0_pred, pred, y):
    fixed_miss = int(np.sum((a0_pred == 0) & (y == 1) & (pred == 1)))
    fixed_fa = int(np.sum((a0_pred == 1) & (y == 0) & (pred == 0)))
    broken_miss = int(np.sum((a0_pred == 1) & (y == 1) & (pred == 0)))
    broken_fa = int(np.sum((a0_pred == 0) & (y == 0) & (pred == 1)))
    return fixed_miss, fixed_fa, broken_miss, broken_fa


def build_patient_index(patient_ids):
    order = np.argsort(patient_ids, kind="stable")
    sorted_pids = patient_ids[order]
    unique_pids, start = np.unique(sorted_pids, return_index=True)
    groups = np.split(order, start[1:])
    return dict(zip(unique_pids, groups)), unique_pids


def lr_pipeline_factory():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])


def build_matrix(df, neural_prob, cols):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(df[col].to_numpy(), nan=0.0)
        missing = df[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def fit_lr_oof_nested(X, y, groups):
    """Fit per outer fold; return oof_prob/oof_pred AND the fitted model + threshold per fold."""
    folds = np.unique(groups)
    oof_prob = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    per_fold = {}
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
        per_fold[int(k)] = (model, threshold, test_mask)
    return oof_prob, oof_pred, per_fold


def swap_predict(per_fold, X_swapped, y):
    """Apply each fold's already-fitted model/threshold to the SAME held-out
    rows but built from a different measurement source."""
    oof_prob = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    for k, (model, threshold, test_mask) in per_fold.items():
        test_prob = model.predict_proba(X_swapped[test_mask])[:, 1]
        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred


def summarize(name, y, a0_pred, prob, pred, boot_index_sets, a0_prob):
    cm = confusion_counts(y, pred)
    auprc = float(average_precision_score(y, prob))
    a0_auprc = float(average_precision_score(y, a0_prob))
    fm, ffa, bm, bfa = fixed_broken(a0_pred, pred, y)
    net = (fm + ffa) - (bm + bfa)
    net_boot, auprc_diff_boot = [], []
    for idx in boot_index_sets:
        yb, a0b, pb = y[idx], a0_pred[idx], pred[idx]
        fmb, ffab, bmb, bfab = fixed_broken(a0b, pb, yb)
        net_boot.append((fmb + ffab) - (bmb + bfab))
        try:
            auprc_diff_boot.append(average_precision_score(yb, prob[idx]) - average_precision_score(yb, a0_prob[idx]))
        except ValueError:
            auprc_diff_boot.append(np.nan)
    net_boot = np.array(net_boot); auprc_diff_boot = np.array(auprc_diff_boot)
    return {
        "F1": cm["F1"], "sensitivity": cm["sensitivity"], "precision": cm["precision"],
        "AUPRC": auprc, "AUPRC_vs_A0": auprc - a0_auprc,
        "AUPRC_diff_ci95": [float(np.nanpercentile(auprc_diff_boot, 2.5)), float(np.nanpercentile(auprc_diff_boot, 97.5))],
        "fixed": fm + ffa, "broken": bm + bfa, "net": net, "fixed_broken_ratio": (fm + ffa) / (bm + bfa) if (bm + bfa) else float("inf"),
        "net_ci95": [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))],
    }


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    unig = pd.read_csv(UNIG_CSV, usecols=UNIG_USECOLS, index_col="ecg_id").reindex(preds8.index)
    wave = pd.read_csv(WAVE_CSV, index_col="ecg_id").reindex(preds8.index)

    # --- (a) coverage ---
    coverage = {
        "PR_Int_Global": "pr_ms (direct)",
        "QRS_Dur_Global": "qrs_ms (direct)",
        "HR__Global": "derived from rr_ms: 60000 / rr_ms",
        "R_Amp_V1": "NOT PRODUCED (wave model gives global intervals only, no per-lead amplitude)",
        "S_Amp_V1": "NOT PRODUCED",
        "Rp_Amp_V1": "NOT PRODUCED",
        "R_Amp_V6": "NOT PRODUCED",
        "S_Amp_V6": "NOT PRODUCED",
        "Q_Amp_V6": "NOT PRODUCED",
    }

    # Build Uni-G-side G-lite columns + missing flags
    df_unig = pd.DataFrame(index=preds8.index)
    for col in GLITE_COLS:
        df_unig[col] = unig[col].to_numpy()
        df_unig[f"{col}_missing"] = unig[col].isna().astype(int).to_numpy()

    # Build wave-model-side G-lite columns (same 3 quantities, wave model source)
    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)
    df_wave = pd.DataFrame({
        "PR_Int_Global": wave["pr_ms"].to_numpy(),
        "PR_Int_Global_missing": wave["pr_ms"].isna().astype(int).to_numpy(),
        "QRS_Dur_Global": wave["qrs_ms"].to_numpy(),
        "QRS_Dur_Global_missing": wave["qrs_ms"].isna().astype(int).to_numpy(),
        "HR__Global": hr_wave,
        "HR__Global_missing": np.isnan(hr_wave).astype(int),
    }, index=preds8.index)

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    report = {"coverage_of_Gs_9_inputs": coverage, "glite_definition": GLITE_COLS, "per_diagnosis": {}}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"=== {name} ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()

        a0_prob, a0_pred, _ = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)

        X_glite_unig = build_matrix(df_unig, neural_prob, GLITE_COLS)
        glite_prob, glite_pred, glite_per_fold = fit_lr_oof_nested(X_glite_unig, y, groups)

        X_glite_wave = build_matrix(df_wave, neural_prob, GLITE_COLS)
        swap_prob, swap_pred = swap_predict(glite_per_fold, X_glite_wave, y)

        report["per_diagnosis"][name] = {
            "n_positive": int(y.sum()),
            "G_lite_on_UniG": summarize(name, y, a0_pred, glite_prob, glite_pred, boot_index_sets, a0_prob),
            "G_lite_scored_with_wave_model": summarize(name, y, a0_pred, swap_prob, swap_pred, boot_index_sets, a0_prob),
        }
        print(f"  G-lite/UniG  NET={report['per_diagnosis'][name]['G_lite_on_UniG']['net']}  "
              f"G-lite/wave  NET={report['per_diagnosis'][name]['G_lite_scored_with_wave_model']['net']}", flush=True)

    # --- (d) SBRAD RR investigation ---
    sbrad_mask = positive_label(meta8, "SBRAD", min_likelihood=0.0).to_numpy()
    rr_wave = wave["rr_ms"].to_numpy()
    rr_unig = unig["RR_Mean_Global"].to_numpy()
    n_beats = wave["n_beats"].to_numpy()
    both = sbrad_mask & ~np.isnan(rr_wave) & ~np.isnan(rr_unig)
    ratio = rr_wave[both] / rr_unig[both]
    diff = rr_wave[both] - rr_unig[both]
    half_count = int(np.sum((ratio > 0.40) & (ratio < 0.60)))
    double_count = int(np.sum((ratio > 1.8) & (ratio < 2.2)))
    report["sbrad_rr_investigation"] = {
        "n_sbrad_both_present": int(both.sum()),
        "mae_ms": float(np.mean(np.abs(diff))),
        "bias_ms": float(np.mean(diff)),
        "ratio_wave_over_unig_mean": float(np.mean(ratio)),
        "ratio_wave_over_unig_median": float(np.median(ratio)),
        "n_near_half_ratio_wave_double_counted_unig_or_unig_missed_beat": half_count,
        "n_near_double_ratio_wave_missed_beat": double_count,
        "pct_near_half_or_double": round(100 * (half_count + double_count) / both.sum(), 2) if both.sum() else None,
        "n_beats_distribution_sbrad": pd.Series(n_beats[both]).value_counts().sort_index().to_dict(),
        "mean_abs_diff_by_n_beats": {
            str(nb): float(np.mean(np.abs(diff[n_beats[both] == nb])))
            for nb in sorted(set(n_beats[both]))
        },
    }

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

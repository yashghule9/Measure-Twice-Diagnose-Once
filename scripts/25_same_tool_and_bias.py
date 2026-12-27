"""Tasks 1 and 2 of Parth's latest instruction. Folds 1-8 only, CPU, run
alongside (not instead of) the backgrounded ResNet training.

Task 1 (SAME-TOOL TEST): fit G-lite (PR, QRS, heart rate) on the wave
model's own measurements and test it on the wave model's own measurements -
same leave-one-fold-out nested CV as every other system. Report A0,
G-lite-on-UniG, G-lite-on-wave (same-tool), and the already-run failed swap
(G-lite fit on UniG, scored with the wave model), side by side.

Task 2 (WHY THE SWAP FAILED): bias (mean) and spread (SD) of wave-model
minus Uni-G, for PR, QRS and heart rate, per diagnosis and for NORM.

Per the pre-registered configs/chapman_decision_rule.yaml, this script's
pooled NET(G-lite-on-wave-model vs A0) number is what the Chapman decision
rule reads against - nothing here is a new design, it is the same G-lite
already defined in results/24_chapman_readiness.json, just fit on a
different measurement source.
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
OUT_JSON = "results/25_same_tool_and_bias.json"

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
GLITE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]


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
    fn = int(np.sum((pred == 0) & (y == 1)))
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
    oof_prob = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    for k, (model, threshold, test_mask) in per_fold.items():
        test_prob = model.predict_proba(X_swapped[test_mask])[:, 1]
        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred


def summarize(y, a0_pred, a0_prob, prob, pred, boot_index_sets):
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
        "fixed": fm + ffa, "broken": bm + bfa, "net": net,
        "fixed_broken_ratio": (fm + ffa) / (bm + bfa) if (bm + bfa) else float("inf"),
        "net_ci95": [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))],
    }


def bias_spread(wave_vals, unig_vals):
    both = ~np.isnan(wave_vals) & ~np.isnan(unig_vals)
    n = int(both.sum())
    if n == 0:
        return {"n": 0, "bias_ms_or_bpm": None, "spread_sd": None}
    diff = wave_vals[both] - unig_vals[both]
    return {"n": n, "bias": round(float(np.mean(diff)), 2), "spread_sd": round(float(np.std(diff)), 2)}


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    unig = pd.read_csv(UNIG_CSV, usecols=["ecg_id"] + GLITE_COLS, index_col="ecg_id").reindex(preds8.index)
    wave = pd.read_csv(WAVE_CSV, index_col="ecg_id").reindex(preds8.index)

    df_unig = pd.DataFrame(index=preds8.index)
    for col in GLITE_COLS:
        df_unig[col] = unig[col].to_numpy()
        df_unig[f"{col}_missing"] = unig[col].isna().astype(int).to_numpy()

    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)
    wave_cols = {"PR_Int_Global": wave["pr_ms"].to_numpy(),
                 "QRS_Dur_Global": wave["qrs_ms"].to_numpy(),
                 "HR__Global": hr_wave}
    df_wave = pd.DataFrame(index=preds8.index)
    for col in GLITE_COLS:
        df_wave[col] = wave_cols[col]
        df_wave[f"{col}_missing"] = np.isnan(wave_cols[col]).astype(int)

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    report = {"glite_cols": GLITE_COLS, "per_diagnosis": {}}
    pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in ["G_lite_on_UniG", "G_lite_on_wave", "G_lite_scored_with_wave_model"]}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"=== {name} ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()

        a0_prob, a0_pred, _ = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)

        X_unig = build_matrix(df_unig, neural_prob, GLITE_COLS)
        unig_prob, unig_pred, unig_per_fold = fit_lr_oof_nested(X_unig, y, groups)

        X_wave = build_matrix(df_wave, neural_prob, GLITE_COLS)
        wave_prob, wave_pred, _ = fit_lr_oof_nested(X_wave, y, groups)  # same-tool: fit AND test on wave

        swap_prob, swap_pred = swap_predict(unig_per_fold, X_wave, y)  # failed swap (already known, recomputed for the same table)

        systems = {
            "G_lite_on_UniG": (unig_prob, unig_pred),
            "G_lite_on_wave": (wave_prob, wave_pred),
            "G_lite_scored_with_wave_model": (swap_prob, swap_pred),
        }
        diag_out = {"n_positive": int(y.sum())}
        for sysname, (prob, pred) in systems.items():
            s = summarize(y, a0_pred, a0_prob, prob, pred, boot_index_sets)
            diag_out[sysname] = s
            for b_i, idx in enumerate(boot_index_sets):
                yb, a0b, pb = y[idx], a0_pred[idx], pred[idx]
                fmb, ffab, bmb, bfab = fixed_broken(a0b, pb, yb)
                pooled_net_boot[sysname][b_i] += (fmb + ffab) - (bmb + bfab)
        report["per_diagnosis"][name] = diag_out
        print(f"  UniG NET={diag_out['G_lite_on_UniG']['net']}  wave-same-tool NET={diag_out['G_lite_on_wave']['net']}  "
              f"failed-swap NET={diag_out['G_lite_scored_with_wave_model']['net']}", flush=True)

    report["pooled"] = {
        sysname: {"net": float(np.sum([report["per_diagnosis"][d[2]][sysname]["net"] for d in DIAGNOSES])),
                   "net_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        for sysname, boot in pooled_net_boot.items()
    }
    print("pooled:", json.dumps(report["pooled"], indent=2), flush=True)

    # --- Task 2: bias/spread of wave - UniG, per diagnosis + NORM, for PR/QRS/HR ---
    bias_report = {}
    pairs = [("PR_Int_Global", "pr_ms_derived"), ("QRS_Dur_Global", "qrs_ms_derived"), ("HR__Global", "hr_derived")]
    groups_for_bias = [("NORM", "NORM")] + [(d[2], d[1]) for d in DIAGNOSES]
    for label, scp in groups_for_bias:
        mask = positive_label(meta8, scp, min_likelihood=0.0).to_numpy()
        bias_report[label] = {
            "n_records": int(mask.sum()),
            "PR": bias_spread(wave["pr_ms"].to_numpy()[mask], unig["PR_Int_Global"].to_numpy()[mask]),
            "QRS": bias_spread(wave["qrs_ms"].to_numpy()[mask], unig["QRS_Dur_Global"].to_numpy()[mask]),
            "HR": bias_spread(hr_wave[mask], unig["HR__Global"].to_numpy()[mask]),
        }
    report["bias_spread_wave_minus_unig"] = bias_report

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

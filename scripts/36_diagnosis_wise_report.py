"""Diagnosis-wise results, both classifiers, folds 1-8 only - item 1 of the
professor's review. Same leave-one-fold-out nested CV already used for
every comparison in this project (scripts/21, 25, 29) - no fitting method
is changed here, only more statistics are computed from the same
predictions: specificity (missing from every earlier table), a paired
bootstrap CI for the CHANGE from A0 in sensitivity/specificity/precision/
F1/net/AUPRC, macro-F1, and a "possible harm" flag per diagnosis.

No freeze, no tag, folds 9/10/Chapman untouched - this is folds 1-8 CV,
same as every earlier report.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, ".")
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

RIBEIRO_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
RESNET_CSV = "results/23_resnet_oof_predictions_folds1to8.csv"
WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
N_BOOTSTRAP = 1000
OUT_JSON = "results/36_diagnosis_wise_report.json"

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
          "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
GLITE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]
TREE_DEPTH = {"1AVB": 1, "CRBBB": 3, "CLBBB": 3}
MIN_LEAF = 20
ONTOLOGY_FEATURES = {
    "1AVB": ["PR_Int_Global"],
    "CRBBB": ["QRS_Dur_Global", "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "S_Amp_V6"],
    "CLBBB": ["QRS_Dur_Global", "R_Amp_V1", "R_Amp_V6"],
}
GBM_PARAM_GRID = {"max_iter": [30, 60], "max_depth": [2, 3], "learning_rate": [0.1], "l2_regularization": [0.0, 1.0]}
ALL_SYSTEMS = ["C", "E", "G", "H", "G_lite_wave"]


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
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, F1=f1, sensitivity=sensitivity, specificity=specificity, precision=precision)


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


def build_E_matrix(df, neural_prob, cols, reference):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(df[col].to_numpy(), nan=0.0)
        missing = df[f"{col}_missing"].to_numpy().astype(float)
        parts.append(((vals - reference[col]) * (1 - missing)).reshape(-1, 1))
    for col in cols:
        parts.append(df[f"{col}_missing"].to_numpy().astype(float).reshape(-1, 1))
    return np.hstack(parts)


def build_reference_values(df, y, cols):
    ref = {}
    neg = y == 0
    for col in cols:
        vals = df[col].to_numpy()
        missing = df[f"{col}_missing"].to_numpy().astype(bool)
        ref[col] = float(np.median(vals[neg & (~missing)]))
    return ref


def leaf_evidence_table(tree, X_train_vals, y_train, missing_mask_train):
    ok = ~missing_mask_train
    leaf_id = tree.apply(X_train_vals[ok]); y_ok = y_train[ok]
    n_d = int(y_ok.sum()); n_nd = int((1 - y_ok).sum())
    table = {}
    for leaf in np.unique(leaf_id):
        in_leaf = leaf_id == leaf
        nd = int(y_ok[in_leaf].sum()); nnd = int((1 - y_ok[in_leaf]).sum())
        table[int(leaf)] = float(np.log(((nd + 1) / (n_d + 2)) / ((nnd + 1) / (n_nd + 2))))
    return table


def fit_tree_evidence_oof(X_raw, missing_any, y, groups, depth):
    folds = np.unique(groups)
    oof_evidence = np.zeros(len(y))
    for k in folds:
        test_mask = groups == k; train_mask = ~test_mask
        X_train, y_train, miss_train = X_raw[train_mask], y[train_mask], missing_any[train_mask]
        X_test, miss_test = X_raw[test_mask], missing_any[test_mask]
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=42)
        ok = ~miss_train
        tree.fit(X_train[ok], y_train[ok])
        table = leaf_evidence_table(tree, X_train, y_train, miss_train)
        leaf_id = tree.apply(X_test)
        ev = np.array([table.get(int(l), 0.0) for l in leaf_id])
        ev[miss_test] = 0.0
        oof_evidence[test_mask] = ev
    return oof_evidence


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


def fit_gbm_oof_nested(X, y, groups):
    folds = np.unique(groups)
    oof_prob = np.zeros(len(y)); oof_pred = np.zeros(len(y), dtype=int)
    for k in folds:
        test_mask = groups == k; train_mask = ~test_mask
        X_train, y_train, g_train = X[train_mask], y[train_mask], groups[train_mask]
        X_test = X[test_mask]
        inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))
        base = HistGradientBoostingClassifier(random_state=42)
        search = GridSearchCV(base, GBM_PARAM_GRID, cv=inner_cv, scoring="average_precision", n_jobs=2, refit=True)
        search.fit(X_train, y_train, groups=g_train)
        tuned = HistGradientBoostingClassifier(random_state=42, **search.best_params_)
        inner_oof_prob = cross_val_predict(tuned, X_train, y_train, cv=inner_cv, groups=g_train,
                                            method="predict_proba", n_jobs=1)[:, 1]
        threshold = best_f1_threshold(y_train, inner_oof_prob)
        test_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred


def ci95(boot_vals):
    return [float(np.nanpercentile(boot_vals, 2.5)), float(np.nanpercentile(boot_vals, 97.5))]


def diag_stats(y, a0_pred, a0_prob, pred, prob, boot_index_sets, a0_cm_boot, a0_auprc_boot):
    """Point estimates + paired bootstrap CI for the CHANGE from A0, for one
    system on one diagnosis. a0_cm_boot/a0_auprc_boot are precomputed once
    per diagnosis (same for every system, since A0 doesn't change)."""
    cm = confusion_counts(y, pred)
    auprc = float(average_precision_score(y, prob))
    a0_cm = confusion_counts(y, a0_pred)
    a0_auprc = float(average_precision_score(y, a0_prob))
    fm, ffa, bm, bfa = fixed_broken(a0_pred, pred, y)
    net_point = (fm + ffa) - (bm + bfa)

    sens_diff_boot, spec_diff_boot, prec_diff_boot, f1_diff_boot = [], [], [], []
    net_boot, auprc_diff_boot = [], []
    for i, idx in enumerate(boot_index_sets):
        yb, predb, a0b = y[idx], pred[idx], a0_pred[idx]
        cmb = confusion_counts(yb, predb)
        sens_diff_boot.append(cmb["sensitivity"] - a0_cm_boot[i]["sensitivity"])
        spec_diff_boot.append(cmb["specificity"] - a0_cm_boot[i]["specificity"])
        prec_diff_boot.append(cmb["precision"] - a0_cm_boot[i]["precision"])
        f1_diff_boot.append(cmb["F1"] - a0_cm_boot[i]["F1"])
        fmb, ffab, bmb, bfab = fixed_broken(a0b, predb, yb)
        net_boot.append((fmb + ffab) - (bmb + bfab))
        if 0 < yb.sum() < len(yb):
            auprc_diff_boot.append(float(average_precision_score(yb, prob[idx])) - a0_auprc_boot[i])
        else:
            auprc_diff_boot.append(np.nan)

    sensitivity_change = cm["sensitivity"] - a0_cm["sensitivity"]
    f1_change = cm["F1"] - a0_cm["F1"]
    harm_reasons = []
    if sensitivity_change < 0:
        harm_reasons.append(f"sensitivity down {sensitivity_change:+.3f} vs A0")
    if f1_change < 0:
        harm_reasons.append(f"F1 down {f1_change:+.3f} vs A0")
    if net_point < 0:
        harm_reasons.append(f"net negative ({net_point})")

    return {
        **cm, "AUPRC": auprc,
        "fixed_total": fm + ffa, "broken_total": bm + bfa, "net_point": int(net_point),
        "fixed_missed_case_now_caught": int(fm), "fixed_false_alarm_now_quiet": int(ffa),
        "broken_real_case_now_missed": int(bm), "broken_new_false_alarm": int(bfa),
        "net_95ci": ci95(net_boot),
        "sensitivity_change_vs_A0": sensitivity_change, "sensitivity_change_95ci": ci95(sens_diff_boot),
        "specificity_change_vs_A0": cm["specificity"] - a0_cm["specificity"], "specificity_change_95ci": ci95(spec_diff_boot),
        "precision_change_vs_A0": cm["precision"] - a0_cm["precision"], "precision_change_95ci": ci95(prec_diff_boot),
        "F1_change_vs_A0": f1_change, "F1_change_95ci": ci95(f1_diff_boot),
        "AUPRC_change_vs_A0": auprc - a0_auprc, "AUPRC_change_95ci": ci95(auprc_diff_boot),
        "possible_harm": len(harm_reasons) > 0, "harm_reasons": harm_reasons,
    }


def run_classifier(label, pred_csv):
    preds = pd.read_csv(pred_csv, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")
    wave = pd.read_csv(WAVE_CSV, index_col="ecg_id").reindex(preds8.index)
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    all_cols = sorted(set(G_COLS) | set(sum(ONTOLOGY_FEATURES.values(), [])))
    cols = {}
    for col in all_cols:
        vals = unig_full[col].reindex(preds8.index).to_numpy() if col in unig_full.columns else np.full(len(preds8), np.nan)
        cols[col] = vals
        cols[f"{col}_missing"] = np.isnan(vals).astype(int)
    unig8 = pd.DataFrame(cols, index=preds8.index)
    X_raw_tree = np.nan_to_num(unig8[G_COLS].to_numpy(), nan=0.0)
    missing_any_tree = (unig8[[f"{c}_missing" for c in G_COLS]].to_numpy().sum(axis=1) > 0)

    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)
    wave_vals = {"PR_Int_Global": wave["pr_ms"].to_numpy(), "QRS_Dur_Global": wave["qrs_ms"].to_numpy(), "HR__Global": hr_wave}
    wave_df = pd.DataFrame(index=preds8.index)
    for col in GLITE_COLS:
        wave_df[col] = wave_vals[col]
        wave_df[f"{col}_missing"] = np.isnan(wave_vals[col]).astype(int)

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    report = {}
    pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in ALL_SYSTEMS}
    pooled_auprc_diff_boot = {s: [] for s in ALL_SYSTEMS}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"=== [{label}] {name} ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()

        a0_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)
        a0_cm_boot = [confusion_counts(y[idx], a0_pred[idx]) for idx in boot_index_sets]
        a0_auprc_boot = [float(average_precision_score(y[idx], a0_prob[idx])) if 0 < y[idx].sum() < len(idx) else np.nan
                          for idx in boot_index_sets]

        evidence = fit_tree_evidence_oof(X_raw_tree, missing_any_tree, y, groups, TREE_DEPTH[name])
        p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
        X_c = np.column_stack([np.log(p_clip / (1 - p_clip)), evidence])
        c_prob, c_pred = fit_lr_oof_nested(X_c, y, groups)

        ref = build_reference_values(unig8, y, ONTOLOGY_FEATURES[name])
        X_e = build_E_matrix(unig8, neural_prob, ONTOLOGY_FEATURES[name], ref)
        e_prob, e_pred = fit_lr_oof_nested(X_e, y, groups)

        X_g = build_matrix(unig8, neural_prob, G_COLS)
        g_prob, g_pred = fit_lr_oof_nested(X_g, y, groups)

        h_prob, h_pred = fit_gbm_oof_nested(X_g, y, groups)

        X_gl = build_matrix(wave_df, neural_prob, GLITE_COLS)
        gl_prob, gl_pred = fit_lr_oof_nested(X_gl, y, groups)
        print("  A0/C/E/G/H/G_lite_wave all fit", flush=True)

        systems = {"C": (c_prob, c_pred), "E": (e_prob, e_pred), "G": (g_prob, g_pred),
                   "H": (h_prob, h_pred), "G_lite_wave": (gl_prob, gl_pred)}
        a0_cm = confusion_counts(y, a0_pred)
        diag_out = {"n": int(len(y)), "n_positive": int(y.sum()),
                    "A0": {**a0_cm, "AUPRC": float(average_precision_score(y, a0_prob))}}
        for sysname, (prob, pred) in systems.items():
            s = diag_stats(y, a0_pred, a0_prob, pred, prob, boot_index_sets, a0_cm_boot, a0_auprc_boot)
            diag_out[sysname] = s
            pooled_net_boot[sysname] += np.array([
                sum(fixed_broken(a0_pred[idx], pred[idx], y[idx])[:2]) - sum(fixed_broken(a0_pred[idx], pred[idx], y[idx])[2:])
                for idx in boot_index_sets
            ])
            diag_auprc_boot = []
            for i, idx in enumerate(boot_index_sets):
                yb = y[idx]
                diag_auprc_boot.append(float(average_precision_score(yb, prob[idx])) - a0_auprc_boot[i]
                                        if 0 < yb.sum() < len(yb) else np.nan)
            pooled_auprc_diff_boot[sysname].append(diag_auprc_boot)
            flag = " [POSSIBLE HARM: " + "; ".join(s["harm_reasons"]) + "]" if s["possible_harm"] else ""
            print(f"  {name} {sysname}: sens={s['sensitivity']:.3f} spec={s['specificity']:.3f} "
                  f"prec={s['precision']:.3f} F1={s['F1']:.3f} AUPRC={s['AUPRC']:.3f} "
                  f"net={s['net_point']} {s['net_95ci']}{flag}", flush=True)
        report[name] = diag_out

    pooled = {}
    for sysname in ALL_SYSTEMS:
        ft = sum(report[n][sysname]["fixed_total"] for n in ["1AVB", "CRBBB", "CLBBB"])
        bt = sum(report[n][sysname]["broken_total"] for n in ["1AVB", "CRBBB", "CLBBB"])
        macro_auprc_diff_boot = np.nanmean(np.array(pooled_auprc_diff_boot[sysname]), axis=0)
        pooled[sysname] = {
            "F1_macro": float(np.mean([report[n][sysname]["F1"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "sensitivity_macro": float(np.mean([report[n][sysname]["sensitivity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "specificity_macro": float(np.mean([report[n][sysname]["specificity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "fixed_total": ft, "broken_total": bt, "net_point": ft - bt, "net_95ci": ci95(pooled_net_boot[sysname]),
            "AUPRC_change_point": float(np.nanmean(macro_auprc_diff_boot)), "AUPRC_change_95ci": ci95(macro_auprc_diff_boot),
            "any_diagnosis_possible_harm": any(report[n][sysname]["possible_harm"] for n in ["1AVB", "CRBBB", "CLBBB"]),
        }
    pooled["A0"] = {
        "F1_macro": float(np.mean([report[n]["A0"]["F1"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "sensitivity_macro": float(np.mean([report[n]["A0"]["sensitivity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "specificity_macro": float(np.mean([report[n]["A0"]["specificity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
    }
    return {"per_diagnosis": report, "pooled": pooled}


def main():
    out = {"ribeiro": run_classifier("ribeiro", RIBEIRO_CSV), "resnet": run_classifier("resnet", RESNET_CSV)}
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

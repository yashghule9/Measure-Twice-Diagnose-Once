"""One unified table: A0, C, E, G, H - folds 1-8, all diagnoses + pooled.

Everything in this script is refit from scratch, sharing the SAME leave-one-
fold-out scheme, the SAME A0, and the SAME 1000 patient-level bootstrap draws
across all five systems and all three diagnoses - so "pooled" is a genuine
joint bootstrap (same draws reused per diagnosis, then summed/averaged), not
three separately-computed intervals stitched together after the fact.

C = Phase 4's small-tree evidence + 2-feature combiner (reports/10).
E = ontology-guided graded evidence (reports/11).
G = logistic regression on the neural score + ALL 9 raw measurements, exact
    inputs stated in the printed diagnostic block and the output JSON
    (PR_Int_Global, QRS_Dur_Global, HR__Global, R_Amp_V1, S_Amp_V1,
    Rp_Amp_V1, R_Amp_V6, S_Amp_V6, Q_Amp_V6 - each as raw value, nan->0
    filled, plus its own missing flag - the fix was loading the full Uni-G
    file instead of the 7-column core_measurements() filter).
H = gradient boosting on G's exact inputs, hyperparameters tuned by grid
    search strictly inside each outer fold's training part.
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
N_BOOTSTRAP = 1000

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
          "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
TREE_DEPTH = {"1AVB": 1, "CRBBB": 3, "CLBBB": 3}
MIN_LEAF = 20
ONTOLOGY_FEATURES = {
    "1AVB": ["PR_Int_Global"],
    "CRBBB": ["QRS_Dur_Global", "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "S_Amp_V6"],
    "CLBBB": ["QRS_Dur_Global", "R_Amp_V1", "R_Amp_V6"],
}
GBM_PARAM_GRID = {"max_iter": [30, 60], "max_depth": [2, 3], "learning_rate": [0.1], "l2_regularization": [0.0, 1.0]}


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


def build_patient_index(patient_ids):
    order = np.argsort(patient_ids, kind="stable")
    sorted_pids = patient_ids[order]
    unique_pids, start = np.unique(sorted_pids, return_index=True)
    groups = np.split(order, start[1:])
    return dict(zip(unique_pids, groups)), unique_pids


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


def build_reference_values(unig8, y, cols):
    ref = {}
    neg = y == 0
    for col in cols:
        vals = unig8[col].to_numpy()
        missing = unig8[f"{col}_missing"].to_numpy().astype(bool)
        ref[col] = float(np.median(vals[neg & (~missing)]))
    return ref


def build_E_matrix(unig8, neural_prob, cols, reference):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(unig8[col].to_numpy(), nan=0.0)
        missing = unig8[f"{col}_missing"].to_numpy().astype(float)
        parts.append(((vals - reference[col]) * (1 - missing)).reshape(-1, 1))
    for col in cols:
        parts.append(unig8[f"{col}_missing"].to_numpy().astype(float).reshape(-1, 1))
    return np.hstack(parts)


def build_G_matrix(unig8, neural_prob, cols):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(unig8[col].to_numpy(), nan=0.0)
        missing = unig8[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def fixed_broken(a0_pred, pred, y):
    fixed_miss = int(np.sum((a0_pred == 0) & (y == 1) & (pred == 1)))
    fixed_fa = int(np.sum((a0_pred == 1) & (y == 0) & (pred == 0)))
    broken_miss = int(np.sum((a0_pred == 1) & (y == 1) & (pred == 0)))
    broken_fa = int(np.sum((a0_pred == 0) & (y == 0) & (pred == 1)))
    return fixed_miss, fixed_fa, broken_miss, broken_fa


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")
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

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    report = {}
    pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in ["C", "E", "G", "H"]}
    pooled_auprc_diff_boot = {s: [] for s in ["C", "E", "G", "H"]}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"=== {name} ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()

        a0_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)

        evidence = fit_tree_evidence_oof(X_raw_tree, missing_any_tree, y, groups, TREE_DEPTH[name])
        X_c = np.column_stack([np.log(np.clip(neural_prob, 1e-6, 1 - 1e-6) / (1 - np.clip(neural_prob, 1e-6, 1 - 1e-6))), evidence])
        c_prob, c_pred = fit_lr_oof_nested(X_c, y, groups)
        print("  C done", flush=True)

        ref = build_reference_values(unig8, y, ONTOLOGY_FEATURES[name])
        X_e = build_E_matrix(unig8, neural_prob, ONTOLOGY_FEATURES[name], ref)
        e_prob, e_pred = fit_lr_oof_nested(X_e, y, groups)
        print("  E done", flush=True)

        X_g = build_G_matrix(unig8, neural_prob, G_COLS)
        g_prob, g_pred = fit_lr_oof_nested(X_g, y, groups)
        print("  G done", flush=True)

        h_prob, h_pred = fit_gbm_oof_nested(X_g, y, groups)
        print("  H done", flush=True)

        systems = {"A0": (a0_prob, a0_pred), "C": (c_prob, c_pred), "E": (e_prob, e_pred),
                   "G": (g_prob, g_pred), "H": (h_prob, h_pred)}
        diag_out = {}
        for sysname, (prob, pred) in systems.items():
            cm = confusion_counts(y, pred)
            auprc = float(average_precision_score(y, prob))
            if sysname == "A0":
                fixed_miss = fixed_fa = broken_miss = broken_fa = 0
                net_ci = [0.0, 0.0]; auprc_diff_ci = [0.0, 0.0]; auprc_diff_point = 0.0
            else:
                fixed_miss, fixed_fa, broken_miss, broken_fa = fixed_broken(a0_pred, pred, y)
                net_boot, auprc_diff_boot = [], []
                for idx in boot_index_sets:
                    yy, prd, a0p = y[idx], pred[idx], a0_pred[idx]
                    fixed_s = np.sum((a0p != yy) & (prd == yy))
                    broken_s = np.sum((a0p == yy) & (prd != yy))
                    net_boot.append(fixed_s - broken_s)
                    if 0 < yy.sum() < len(yy):
                        auprc_diff_boot.append(average_precision_score(yy, prob[idx]) - average_precision_score(yy, a0_prob[idx]))
                    else:
                        auprc_diff_boot.append(np.nan)
                net_ci = [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))]
                auprc_diff_ci = [float(np.nanpercentile(auprc_diff_boot, 2.5)), float(np.nanpercentile(auprc_diff_boot, 97.5))]
                auprc_diff_point = auprc - float(average_precision_score(y, a0_prob))
                pooled_net_boot[sysname] += np.array(net_boot)
                pooled_auprc_diff_boot[sysname].append(auprc_diff_boot)
            net_point = (fixed_miss + fixed_fa) - (broken_miss + broken_fa)
            diag_out[sysname] = {
                **cm, "AUPRC": auprc,
                "fixed_miss": fixed_miss, "fixed_false_alarm": fixed_fa,
                "broken_miss": broken_miss, "broken_false_alarm": broken_fa,
                "fixed_total": fixed_miss + fixed_fa, "broken_total": broken_miss + broken_fa,
                "net_point": int(net_point), "net_95ci": net_ci,
                "auprc_diff_vs_A0_point": float(auprc_diff_point), "auprc_diff_vs_A0_95ci": auprc_diff_ci,
            }
            print(f"  {sysname}: F1={cm['F1']:.4f} sens={cm['sensitivity']:.4f} prec={cm['precision']:.4f} "
                  f"AUPRC={auprc:.4f} NET={net_point} {net_ci}", flush=True)
        report[name] = diag_out

    # pooled
    pooled = {}
    for sysname in ["C", "E", "G", "H"]:
        pooled_net = pooled_net_boot[sysname]
        pooled_net_ci = [float(np.percentile(pooled_net, 2.5)), float(np.percentile(pooled_net, 97.5))]
        ft = sum(report[n][sysname]["fixed_total"] for n in ["1AVB", "CRBBB", "CLBBB"])
        bt = sum(report[n][sysname]["broken_total"] for n in ["1AVB", "CRBBB", "CLBBB"])
        macro_auprc_diff_boot = np.nanmean(np.array(pooled_auprc_diff_boot[sysname]), axis=0)
        macro_auprc_diff_ci = [float(np.nanpercentile(macro_auprc_diff_boot, 2.5)), float(np.nanpercentile(macro_auprc_diff_boot, 97.5))]
        pooled[sysname] = {
            "F1_macro": float(np.mean([report[n][sysname]["F1"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "sensitivity_macro": float(np.mean([report[n][sysname]["sensitivity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "precision_macro": float(np.mean([report[n][sysname]["precision"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "AUPRC_macro": float(np.mean([report[n][sysname]["AUPRC"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
            "fixed_total": ft, "broken_total": bt, "net_point": ft - bt, "net_95ci": pooled_net_ci,
            "auprc_diff_vs_A0_point": float(np.nanmean(macro_auprc_diff_boot)), "auprc_diff_vs_A0_95ci": macro_auprc_diff_ci,
        }
    pooled["A0"] = {
        "F1_macro": float(np.mean([report[n]["A0"]["F1"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "sensitivity_macro": float(np.mean([report[n]["A0"]["sensitivity"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "precision_macro": float(np.mean([report[n]["A0"]["precision"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "AUPRC_macro": float(np.mean([report[n]["A0"]["AUPRC"] for n in ["1AVB", "CRBBB", "CLBBB"]])),
        "fixed_total": 0, "broken_total": 0, "net_point": 0, "net_95ci": [0.0, 0.0],
        "auprc_diff_vs_A0_point": 0.0, "auprc_diff_vs_A0_95ci": [0.0, 0.0],
    }

    out = {"per_diagnosis": report, "pooled": pooled,
           "G_exact_inputs": ["logit(neural_prob)"] + sum([[c, f"{c}_missing"] for c in G_COLS], [])}
    with open("results/21_unified_table.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\nWrote results/21_unified_table.json")


if __name__ == "__main__":
    main()

"""Direct comparisons: G against C, E and H - folds 1-8, both classifiers.

Every other table so far reports each system against A0 (the neural score
alone). This script adds the comparison Parth actually asked for: is G
better than C, E and H themselves, not just better than the no-measurement
baseline? Same leave-one-fold-out nested CV, same patient-level bootstrap
(1000 resamples) as scripts/21 and scripts/29 - this recomputes those exact
systems (not re-tuned, not re-designed) so the pairwise NET/AUPRC-diff
intervals are drawn from the same fitted models already reported elsewhere.

Folds 1-8 only. Does not touch folds 9, 10, or Chapman.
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

RIBEIRO_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
RESNET_CSV = "results/23_resnet_oof_predictions_folds1to8.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
N_BOOTSTRAP = 1000
OUT_JSON = "results/30_direct_comparisons.json"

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
REFS = ["C", "E", "H"]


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


def fixed_broken(ref_pred, pred, y):
    fixed_miss = int(np.sum((ref_pred == 0) & (y == 1) & (pred == 1)))
    fixed_fa = int(np.sum((ref_pred == 1) & (y == 0) & (pred == 0)))
    broken_miss = int(np.sum((ref_pred == 1) & (y == 1) & (pred == 0)))
    broken_fa = int(np.sum((ref_pred == 0) & (y == 0) & (pred == 1)))
    return fixed_miss, fixed_fa, broken_miss, broken_fa


def fit_all_systems(neural_prob, y, groups, unig8, X_raw_tree, missing_any_tree, name):
    a0_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)

    evidence = fit_tree_evidence_oof(X_raw_tree, missing_any_tree, y, groups, TREE_DEPTH[name])
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    X_c = np.column_stack([np.log(p_clip / (1 - p_clip)), evidence])
    c_prob, c_pred = fit_lr_oof_nested(X_c, y, groups)

    ref = build_reference_values(unig8, y, ONTOLOGY_FEATURES[name])
    X_e = build_E_matrix(unig8, neural_prob, ONTOLOGY_FEATURES[name], ref)
    e_prob, e_pred = fit_lr_oof_nested(X_e, y, groups)

    X_g = build_G_matrix(unig8, neural_prob, G_COLS)
    g_prob, g_pred = fit_lr_oof_nested(X_g, y, groups)

    h_prob, h_pred = fit_gbm_oof_nested(X_g, y, groups)

    return {
        "A0": (a0_prob, a0_pred), "C": (c_prob, c_pred), "E": (e_prob, e_pred),
        "G": (g_prob, g_pred), "H": (h_prob, h_pred),
    }


def pairwise_stats(y, ref_pred, ref_prob, g_pred, g_prob, boot_index_sets):
    fm, ffa, bm, bfa = fixed_broken(ref_pred, g_pred, y)
    net_point = (fm + ffa) - (bm + bfa)
    auprc_diff_point = float(average_precision_score(y, g_prob) - average_precision_score(y, ref_prob))
    net_boot, auprc_diff_boot = [], []
    for idx in boot_index_sets:
        yy, gp, rp = y[idx], g_pred[idx], ref_pred[idx]
        fmb, ffab, bmb, bfab = fixed_broken(rp, gp, yy)
        net_boot.append((fmb + ffab) - (bmb + bfab))
        if 0 < yy.sum() < len(yy):
            auprc_diff_boot.append(average_precision_score(yy, g_prob[idx]) - average_precision_score(yy, ref_prob[idx]))
        else:
            auprc_diff_boot.append(np.nan)
    net_boot = np.array(net_boot)
    return {
        "net_point": int(net_point),
        "net_95ci": [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))],
        "auprc_diff_point": auprc_diff_point,
        "auprc_diff_95ci": [float(np.nanpercentile(auprc_diff_boot, 2.5)), float(np.nanpercentile(auprc_diff_boot, 97.5))],
        "fixed_total": fm + ffa, "broken_total": bm + bfa,
    }, net_boot, np.array(auprc_diff_boot)


def run_classifier(pred_csv, neural_cols, label):
    preds = pd.read_csv(pred_csv, index_col="ecg_id")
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

    report = {"per_diagnosis": {}}
    pooled_net_boot = {r: np.zeros(N_BOOTSTRAP) for r in REFS}
    pooled_auprc_diff_boot = {r: [] for r in REFS}
    pooled_fixed = {r: 0 for r in REFS}
    pooled_broken = {r: 0 for r in REFS}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"[{label}] === {name} ===", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[neural_cols[model_cls]].to_numpy()

        systems = fit_all_systems(neural_prob, y, groups, unig8, X_raw_tree, missing_any_tree, name)
        g_prob, g_pred = systems["G"]

        diag_out = {}
        for refname in REFS:
            ref_prob, ref_pred = systems[refname]
            stats, net_boot, auprc_diff_boot = pairwise_stats(y, ref_pred, ref_prob, g_pred, g_prob, boot_index_sets)
            diag_out[f"G_vs_{refname}"] = stats
            pooled_net_boot[refname] += net_boot
            pooled_auprc_diff_boot[refname].append(auprc_diff_boot)
            pooled_fixed[refname] += stats["fixed_total"]
            pooled_broken[refname] += stats["broken_total"]
            print(f"  G vs {refname}: NET={stats['net_point']} {stats['net_95ci']} "
                  f"AUPRC_diff={stats['auprc_diff_point']:.4f} {stats['auprc_diff_95ci']}", flush=True)
        report["per_diagnosis"][name] = diag_out

    pooled = {}
    for refname in REFS:
        pooled_net = pooled_net_boot[refname]
        macro_auprc_diff_boot = np.nanmean(np.array(pooled_auprc_diff_boot[refname]), axis=0)
        pooled[f"G_vs_{refname}"] = {
            "net_point": pooled_fixed[refname] - pooled_broken[refname],
            "net_95ci": [float(np.percentile(pooled_net, 2.5)), float(np.percentile(pooled_net, 97.5))],
            "auprc_diff_point": float(np.nanmean(macro_auprc_diff_boot)),
            "auprc_diff_95ci": [float(np.nanpercentile(macro_auprc_diff_boot, 2.5)),
                                float(np.nanpercentile(macro_auprc_diff_boot, 97.5))],
            "fixed_total": pooled_fixed[refname], "broken_total": pooled_broken[refname],
        }
    report["pooled"] = pooled
    return report


def main():
    report = {
        "ribeiro": run_classifier(RIBEIRO_CSV, {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}, "ribeiro"),
        "resnet": run_classifier(RESNET_CSV, {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}, "resnet"),
    }
    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

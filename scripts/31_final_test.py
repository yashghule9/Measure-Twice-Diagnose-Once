"""The final test script - freeze on FIT_FOLDS, score once on TEST_FOLDS.

Two modes:
  --mode rehearsal (default): FIT=(1..6), TEST=(7,8). Both inside folds 1-8,
    no lock involved. This is a SOFTWARE TEST of the mechanics (row counts,
    labels, cutoffs, missing values, output tables) - never reported as a
    result.
  --mode real: FIT=(1..8), TEST=(9,10). Requires --i-have-go-ahead, and the
    prediction CSVs passed in must already contain folds 9 and 10 (this
    script does not run any model inference itself). Calls filter_folds
    with allow_fold9=True, allow_fold10=True explicitly - the single,
    logged unlock act the plan describes. NOT to be run until Parth says GO.

Freezes, for each classifier's neural score: A0, G, C, E, H, and
G-lite(wave model) (Ribeiro only - G-lite is the version that goes to
Chapman, carried here for its own folds-9+10 report per final_test_plan.md
step 2). Each system is refit ONCE on all of FIT_FOLDS combined (never
per-outer-fold), with its decision threshold chosen by a nested
GroupKFold search strictly inside FIT_FOLDS - exactly the "Freezing
procedure" table in final_test_plan.md.

H's exact hyperparameters: the original 8 per-fold grid searches
(scripts/21, scripts/29) never saved their best_params to disk, only the
already-tuned predictions - so there is no recorded modal value to reuse
here. This script instead runs one more small grid search, strictly
inside FIT_FOLDS via nested GroupKFold, same grid as before. This is a
STAND-IN for the "modal of the 8 original runs" rule in
final_test_plan.md's freezing table and should be reconciled with that
table (either by saving best_params next time scripts/21/29 run, or by
formally adopting this fresh-search rule) before --mode real is used for
real. Flagged plainly, not glossed over.
"""
import argparse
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
from src.data.folds import filter_folds
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

RIBEIRO_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
RESNET_CSV = "results/23_resnet_oof_predictions_folds1to8.csv"
WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
N_BOOTSTRAP = 1000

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


def fit_frozen_lr(X_fit, y_fit, g_fit, X_test):
    """Freeze: one LR fit on all of X_fit/y_fit; threshold from a nested
    GroupKFold search strictly inside the fit folds. Returns (frozen test
    prob, frozen test pred, chosen threshold)."""
    inner_cv = GroupKFold(n_splits=len(np.unique(g_fit)))
    inner_oof_prob = cross_val_predict(lr_pipeline_factory(), X_fit, y_fit, cv=inner_cv,
                                        groups=g_fit, method="predict_proba", n_jobs=1)[:, 1]
    threshold = best_f1_threshold(y_fit, inner_oof_prob)
    model = lr_pipeline_factory(); model.fit(X_fit, y_fit)
    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    return test_prob, test_pred, float(threshold)


def fit_frozen_gbm(X_fit, y_fit, g_fit, X_test):
    inner_cv = GroupKFold(n_splits=len(np.unique(g_fit)))
    base = HistGradientBoostingClassifier(random_state=42)
    search = GridSearchCV(base, GBM_PARAM_GRID, cv=inner_cv, scoring="average_precision", n_jobs=2, refit=True)
    search.fit(X_fit, y_fit, groups=g_fit)
    tuned = HistGradientBoostingClassifier(random_state=42, **search.best_params_)
    inner_oof_prob = cross_val_predict(tuned, X_fit, y_fit, cv=inner_cv, groups=g_fit,
                                        method="predict_proba", n_jobs=1)[:, 1]
    threshold = best_f1_threshold(y_fit, inner_oof_prob)
    test_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
    test_pred = (test_prob >= threshold).astype(int)
    return test_prob, test_pred, float(threshold), search.best_params_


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


def frozen_tree_evidence(X_raw_fit, missing_any_fit, y_fit, depth, X_raw_test, missing_any_test):
    tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=42)
    ok = ~missing_any_fit
    tree.fit(X_raw_fit[ok], y_fit[ok])
    table = leaf_evidence_table(tree, X_raw_fit, y_fit, missing_any_fit)
    leaf_id_fit = tree.apply(X_raw_fit)
    ev_fit = np.array([table.get(int(l), 0.0) for l in leaf_id_fit]); ev_fit[missing_any_fit] = 0.0
    leaf_id_test = tree.apply(X_raw_test)
    ev_test = np.array([table.get(int(l), 0.0) for l in leaf_id_test]); ev_test[missing_any_test] = 0.0
    return ev_fit, ev_test


def build_reference_values(df, y, cols):
    ref = {}
    neg = y == 0
    for col in cols:
        vals = df[col].to_numpy()
        missing = df[f"{col}_missing"].to_numpy().astype(bool)
        ref[col] = float(np.median(vals[neg & (~missing)]))
    return ref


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


def build_matrix(df, neural_prob, cols):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(df[col].to_numpy(), nan=0.0)
        missing = df[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def bootstrap_net_auprc(y, a0_pred, a0_prob, pred, prob, boot_index_sets):
    fm, ffa, bm, bfa = fixed_broken(a0_pred, pred, y)
    net_point = (fm + ffa) - (bm + bfa)
    net_boot, auprc_diff_boot = [], []
    for idx in boot_index_sets:
        yy, prd, a0p = y[idx], pred[idx], a0_pred[idx]
        fmb, ffab, bmb, bfab = fixed_broken(a0p, prd, yy)
        net_boot.append((fmb + ffab) - (bmb + bfab))
        if 0 < yy.sum() < len(yy):
            auprc_diff_boot.append(average_precision_score(yy, prob[idx]) - average_precision_score(yy, a0_prob[idx]))
        else:
            auprc_diff_boot.append(np.nan)
    net_boot = np.array(net_boot); auprc_diff_boot = np.array(auprc_diff_boot)
    stats = {
        "fixed_total": fm + ffa, "broken_total": bm + bfa, "net_point": int(net_point),
        "net_95ci": [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))],
        "auprc_diff_point": float(average_precision_score(y, prob) - average_precision_score(y, a0_prob)),
        "auprc_diff_95ci": [float(np.nanpercentile(auprc_diff_boot, 2.5)), float(np.nanpercentile(auprc_diff_boot, 97.5))],
    }
    return stats, net_boot, auprc_diff_boot


def run_pipeline(label, neural_csv, neural_cols, fit_folds, test_folds, allow_fold9, allow_fold10, checks):
    preds = pd.read_csv(neural_csv, index_col="ecg_id")
    preds_fit = filter_folds(preds, fit_folds)
    preds_test = filter_folds(preds, test_folds, allow_fold9=allow_fold9, allow_fold10=allow_fold10)
    meta_fit = load_metadata(PTBXL_DIR).loc[preds_fit.index]
    meta_test = load_metadata(PTBXL_DIR).loc[preds_test.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")

    checks.append({
        "classifier": label, "n_fit": len(preds_fit), "n_test": len(preds_test),
        "fit_folds": list(fit_folds), "test_folds": list(test_folds),
        "fit_patients": int(meta_fit["patient_id"].nunique()), "test_patients": int(meta_test["patient_id"].nunique()),
        "patient_overlap_fit_test": int(len(set(meta_fit["patient_id"]) & set(meta_test["patient_id"]))),
    })

    all_cols = sorted(set(G_COLS) | set(sum(ONTOLOGY_FEATURES.values(), [])))

    def unig_frame(idx):
        cols = {}
        for col in all_cols:
            vals = unig_full[col].reindex(idx).to_numpy() if col in unig_full.columns else np.full(len(idx), np.nan)
            cols[col] = vals
            cols[f"{col}_missing"] = np.isnan(vals).astype(int)
        return pd.DataFrame(cols, index=idx)

    unig_fit = unig_frame(preds_fit.index)
    unig_test = unig_frame(preds_test.index)
    checks.append({
        "classifier": label, "unig_missing_counts_fit": {c: int(unig_fit[f"{c}_missing"].sum()) for c in G_COLS},
        "unig_missing_counts_test": {c: int(unig_test[f"{c}_missing"].sum()) for c in G_COLS},
    })

    g_lite_wave = None
    if label == "ribeiro":
        wave = pd.read_csv(WAVE_CSV, index_col="ecg_id")
        hr_wave_fit = np.where(wave.reindex(preds_fit.index)["rr_ms"].to_numpy() > 0,
                                60000.0 / wave.reindex(preds_fit.index)["rr_ms"].to_numpy(), np.nan)
        hr_wave_test = np.where(wave.reindex(preds_test.index)["rr_ms"].to_numpy() > 0,
                                 60000.0 / wave.reindex(preds_test.index)["rr_ms"].to_numpy(), np.nan)
        wave_vals_fit = {"PR_Int_Global": wave.reindex(preds_fit.index)["pr_ms"].to_numpy(),
                          "QRS_Dur_Global": wave.reindex(preds_fit.index)["qrs_ms"].to_numpy(),
                          "HR__Global": hr_wave_fit}
        wave_vals_test = {"PR_Int_Global": wave.reindex(preds_test.index)["pr_ms"].to_numpy(),
                           "QRS_Dur_Global": wave.reindex(preds_test.index)["qrs_ms"].to_numpy(),
                           "HR__Global": hr_wave_test}
        df_wave_fit = pd.DataFrame(index=preds_fit.index)
        df_wave_test = pd.DataFrame(index=preds_test.index)
        for col in GLITE_COLS:
            df_wave_fit[col] = wave_vals_fit[col]; df_wave_fit[f"{col}_missing"] = np.isnan(wave_vals_fit[col]).astype(int)
            df_wave_test[col] = wave_vals_test[col]; df_wave_test[f"{col}_missing"] = np.isnan(wave_vals_test[col]).astype(int)
        g_lite_wave = (df_wave_fit, df_wave_test)

    patient_to_idx, unique_patients = build_patient_index(meta_test["patient_id"].to_numpy())
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    g_fit_folds = preds_fit["strat_fold"].to_numpy()
    out = {"per_diagnosis": {}, "thresholds": {}}
    pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in ["C", "E", "G", "H", "G_lite_wave"]}
    pooled_auprc_diff_boot = {s: [] for s in ["C", "E", "G", "H", "G_lite_wave"]}
    pooled_fixed = {s: 0 for s in ["C", "E", "G", "H", "G_lite_wave"]}
    pooled_broken = {s: 0 for s in ["C", "E", "G", "H", "G_lite_wave"]}

    for model_cls, scp_code, name in DIAGNOSES:
        print(f"[{label}] === {name} ===", flush=True)
        y_fit = positive_label(meta_fit, scp_code).to_numpy().astype(int)
        y_test = positive_label(meta_test, scp_code).to_numpy().astype(int)
        np_fit = preds_fit[neural_cols[model_cls]].to_numpy()
        np_test = preds_test[neural_cols[model_cls]].to_numpy()

        checks.append({"classifier": label, "diagnosis": name, "n_pos_fit": int(y_fit.sum()),
                        "n_pos_test": int(y_test.sum()), "n_fit": len(y_fit), "n_test": len(y_test)})

        a0_prob, a0_pred, a0_thr = fit_frozen_lr(np_fit.reshape(-1, 1), y_fit, g_fit_folds, np_test.reshape(-1, 1))

        X_raw_tree_fit = np.nan_to_num(unig_fit[G_COLS].to_numpy(), nan=0.0)
        miss_any_fit = (unig_fit[[f"{c}_missing" for c in G_COLS]].to_numpy().sum(axis=1) > 0)
        X_raw_tree_test = np.nan_to_num(unig_test[G_COLS].to_numpy(), nan=0.0)
        miss_any_test = (unig_test[[f"{c}_missing" for c in G_COLS]].to_numpy().sum(axis=1) > 0)
        ev_fit, ev_test = frozen_tree_evidence(X_raw_tree_fit, miss_any_fit, y_fit, TREE_DEPTH[name],
                                                X_raw_tree_test, miss_any_test)
        p_clip_fit = np.clip(np_fit, 1e-6, 1 - 1e-6)
        X_c_fit = np.column_stack([np.log(p_clip_fit / (1 - p_clip_fit)), ev_fit])
        p_clip_test = np.clip(np_test, 1e-6, 1 - 1e-6)
        X_c_test = np.column_stack([np.log(p_clip_test / (1 - p_clip_test)), ev_test])
        c_prob, c_pred, c_thr = fit_frozen_lr(X_c_fit, y_fit, g_fit_folds, X_c_test)

        ref = build_reference_values(unig_fit, y_fit, ONTOLOGY_FEATURES[name])
        X_e_fit = build_E_matrix(unig_fit, np_fit, ONTOLOGY_FEATURES[name], ref)
        X_e_test = build_E_matrix(unig_test, np_test, ONTOLOGY_FEATURES[name], ref)
        e_prob, e_pred, e_thr = fit_frozen_lr(X_e_fit, y_fit, g_fit_folds, X_e_test)

        X_g_fit = build_matrix(unig_fit, np_fit, G_COLS)
        X_g_test = build_matrix(unig_test, np_test, G_COLS)
        g_prob, g_pred, g_thr = fit_frozen_lr(X_g_fit, y_fit, g_fit_folds, X_g_test)

        h_prob, h_pred, h_thr, h_params = fit_frozen_gbm(X_g_fit, y_fit, g_fit_folds, X_g_test)

        systems = {"C": (c_prob, c_pred), "E": (e_prob, e_pred), "G": (g_prob, g_pred), "H": (h_prob, h_pred)}
        if g_lite_wave is not None:
            df_wave_fit, df_wave_test = g_lite_wave
            X_gl_fit = build_matrix(df_wave_fit, np_fit, GLITE_COLS)
            X_gl_test = build_matrix(df_wave_test, np_test, GLITE_COLS)
            gl_prob, gl_pred, gl_thr = fit_frozen_lr(X_gl_fit, y_fit, g_fit_folds, X_gl_test)
            systems["G_lite_wave"] = (gl_prob, gl_pred)
            out["thresholds"].setdefault(name, {})["G_lite_wave"] = gl_thr

        out["thresholds"].setdefault(name, {}).update({"A0": a0_thr, "C": c_thr, "E": e_thr, "G": g_thr, "H": h_thr})
        out.setdefault("H_params", {})[name] = h_params

        diag_out = {"A0": {**confusion_counts(y_test, a0_pred), "AUPRC": float(average_precision_score(y_test, a0_prob))}}
        for sysname, (prob, pred) in systems.items():
            stats, net_boot, auprc_diff_boot = bootstrap_net_auprc(y_test, a0_pred, a0_prob, pred, prob, boot_index_sets)
            cm = confusion_counts(y_test, pred)
            diag_out[sysname] = {**cm, "AUPRC": float(average_precision_score(y_test, prob)), **stats}
            pooled_net_boot[sysname] += net_boot
            pooled_auprc_diff_boot[sysname].append(auprc_diff_boot)
            pooled_fixed[sysname] += stats["fixed_total"]
            pooled_broken[sysname] += stats["broken_total"]
            print(f"  {sysname}: F1={cm['F1']:.4f} NET={stats['net_point']} {stats['net_95ci']}", flush=True)
        out["per_diagnosis"][name] = diag_out

    # pooled NET/AUPRC-diff via a proper joint bootstrap (same draws reused across diagnoses)
    pooled = {}
    for sysname in ["C", "E", "G", "H", "G_lite_wave"]:
        if not any(sysname in out["per_diagnosis"][name] for _, _, name in DIAGNOSES):
            continue
        pooled_net = pooled_net_boot[sysname]
        macro_auprc_diff_boot = np.nanmean(np.array(pooled_auprc_diff_boot[sysname]), axis=0)
        pooled[sysname] = {
            "fixed_total": pooled_fixed[sysname], "broken_total": pooled_broken[sysname],
            "net_point": pooled_fixed[sysname] - pooled_broken[sysname],
            "net_95ci": [float(np.percentile(pooled_net, 2.5)), float(np.percentile(pooled_net, 97.5))],
            "auprc_diff_point": float(np.nanmean(macro_auprc_diff_boot)),
            "auprc_diff_95ci": [float(np.nanpercentile(macro_auprc_diff_boot, 2.5)),
                                float(np.nanpercentile(macro_auprc_diff_boot, 97.5))],
        }
    out["pooled"] = pooled
    return out, checks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rehearsal", "real"], default="rehearsal")
    ap.add_argument("--i-have-go-ahead", action="store_true")
    args = ap.parse_args()

    if args.mode == "real" and not args.i_have_go_ahead:
        print("Refusing: --mode real requires --i-have-go-ahead. Not running.", file=sys.stderr)
        sys.exit(1)

    if args.mode == "rehearsal":
        fit_folds, test_folds = (1, 2, 3, 4, 5, 6), (7, 8)
        allow9 = allow10 = False
        label_note = "REHEARSAL - folds 1-6 fit / 7,8 pretend-test. Software test only, not a result."
    else:
        fit_folds, test_folds = (1, 2, 3, 4, 5, 6, 7, 8), (9, 10)
        allow9, allow10 = True, True
        label_note = "REAL FINAL TEST - folds 1-8 fit / 9+10 test. Requires prediction CSVs that already cover folds 9+10."

    print(label_note)
    checks = []
    report = {"mode": args.mode, "note": label_note}
    report["ribeiro"], checks = run_pipeline("ribeiro", RIBEIRO_CSV, {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"},
                                              fit_folds, test_folds, allow9, allow10, checks)
    report["resnet"], checks = run_pipeline("resnet", RESNET_CSV, {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"},
                                             fit_folds, test_folds, allow9, allow10, checks)
    report["sanity_checks"] = checks

    out_path = f"results/31_final_test_{args.mode}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()

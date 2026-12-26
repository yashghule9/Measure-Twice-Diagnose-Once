"""Step 4 (fixed): does adding measurements to the neural score help?

BUG FOUND AND FIXED (2026-12-26): the first version of this script built
`unig` from `core_measurements()`, which only returns the 7 "*_Global"
columns - so the V1/V6 wave-shape columns requested for G2 were never
actually in that dataframe, silently fell through `build_features`'s
"column not found" branch, and became an all-NaN (hence all-0-after-fill,
hence constant) feature. That is why G2 was bit-for-bit identical to G1.
Fixed by loading the FULL Uni-G file (`load_source`, 749 columns) instead.
A diagnostic block below proves the V1/V6 columns are now real, varied,
and reach the model (nonzero fitted coefficients).

Patient-safe cross-validation: PTB-XL's strat_fold is already patient-wise
(tests/test_leakage_guards.py), so leave-one-fold-out across folds 1-8 (8
outer folds) is patient-safe by construction. Each outer fold's F1
threshold is chosen by nested CV (GroupKFold) strictly inside that fold's
own training data - never touches the held-out fold.

Four variants, same CV scheme, same held-out folds, compared record-for-
record:
  A0: logistic regression on the neural score alone
  G1: A0's input + PR, QRS duration, heart rate (Uni-G Global columns)
  G2: G1's input + V1/V6 wave-shape measurements (R/S/R' amplitude in V1,
      R/S/Q amplitude in V6 - chosen from clinical knowledge before seeing
      any result, not tuned)
  H:  gradient boosting (HistGradientBoostingClassifier), hyperparameters
      tuned by a small grid search INSIDE each outer fold's training part
      only (never on the held-out fold) - this is the overfitting check
      Parth asked for: an untuned fixed config isn't a fair comparison.

Missing values: an explicit `<col>_missing` flag per raw measurement
column, raw value filled with 0 when missing. Same representation fed to
all four variants.

Bootstrap: patient-level, 1000 resamples. Per Parth's correction, the
reported interval is of the PAIRED DIFFERENCE itself (NET = fixed-broken,
and AUPRC_variant - AUPRC_A0), computed per draw, not two separate
intervals compared by eye.
"""
import json
import sys
import numpy as np
import pandas as pd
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

DIAGNOSES = [("1dAVb", "1AVB"), ("RBBB", "CRBBB"), ("LBBB", "CLBBB")]
GLOBAL_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]
V1V6_COLS = ["R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
N_BOOTSTRAP = 1000
GBM_PARAM_GRID = {
    "max_iter": [30, 60],
    "max_depth": [2, 3],
    "learning_rate": [0.1],
    "l2_regularization": [0.0, 1.0],
}


def best_f1_threshold(y_true, y_prob):
    grid = np.linspace(0, 1, 501)
    best_f1, best_t = -1, 0.5
    for t in grid:
        pred = (y_prob >= t).astype(int)
        tp = np.sum((pred == 1) & (y_true == 1)); fp = np.sum((pred == 1) & (y_true == 0))
        fn = np.sum((pred == 0) & (y_true == 1))
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else -1
        if f1 > best_f1:
            best_f1, best_t = f1, t
    return best_t


def build_features(preds8, unig_full, model_cls):
    cols = {"neural_score": preds8[model_cls].to_numpy()}
    feature_names = ["neural_score"]
    for col in GLOBAL_COLS + V1V6_COLS:
        vals = unig_full[col].reindex(preds8.index).to_numpy() if col in unig_full.columns else np.full(len(preds8), np.nan)
        missing = np.isnan(vals).astype(float)
        cols[col] = np.nan_to_num(vals, nan=0.0)
        cols[f"{col}_missing"] = missing
        feature_names += [col, f"{col}_missing"]
    X = pd.DataFrame(cols)
    return X, feature_names


def print_g2_diagnostics(X, feat_names, y):
    print("\n--- G2 diagnostic: V1/V6 columns, as actually used ---")
    g2_cols = ["neural_score"] + sum([[c, f"{c}_missing"] for c in GLOBAL_COLS + V1V6_COLS], [])
    for col in V1V6_COLS:
        vals = X[col].to_numpy()
        miss = X[f"{col}_missing"].to_numpy()
        print(f"  {col}: missing_rate={miss.mean()*100:.3f}%  variance(non-missing)={vals[miss == 0].var():.6f}  "
              f"n_nonmissing={int((miss == 0).sum())}")
    pipe = Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])
    pipe.fit(X[g2_cols], y)
    coefs = pipe.named_steps["lr"].coef_[0]
    print("  Fitted G2 coefficients (full folds 1-8, standardized scale - proves these columns reach the model):")
    for name, c in zip(g2_cols, coefs):
        flag = "  <-- V1/V6" if name in V1V6_COLS else ""
        print(f"    {name:28s} {c:+.4f}{flag}")


def fit_predict_oof(X_cols, y, groups, model_factory, tune_gbm=False):
    folds = np.unique(groups)
    oof_prob = np.zeros(len(y))
    oof_pred = np.zeros(len(y), dtype=int)
    best_params_log = []
    for k in folds:
        test_mask = groups == k
        train_mask = ~test_mask
        X_train, y_train, g_train = X_cols[train_mask], y[train_mask], groups[train_mask]
        X_test = X_cols[test_mask]
        inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))

        if tune_gbm:
            base = HistGradientBoostingClassifier(random_state=42)
            search = GridSearchCV(base, GBM_PARAM_GRID, cv=inner_cv, scoring="average_precision", n_jobs=-1, refit=True)
            search.fit(X_train, y_train, groups=g_train)
            best_params_log.append(search.best_params_)
            tuned = HistGradientBoostingClassifier(random_state=42, **search.best_params_)
            inner_oof_prob = cross_val_predict(
                tuned, X_train, y_train, cv=inner_cv, groups=g_train, method="predict_proba", n_jobs=1,
            )[:, 1]
            threshold = best_f1_threshold(y_train, inner_oof_prob)
            test_prob = search.best_estimator_.predict_proba(X_test)[:, 1]
        else:
            inner_oof_prob = cross_val_predict(
                model_factory(), X_train, y_train, cv=inner_cv, groups=g_train,
                method="predict_proba", n_jobs=1,
            )[:, 1]
            threshold = best_f1_threshold(y_train, inner_oof_prob)
            model = model_factory()
            model.fit(X_train, y_train)
            test_prob = model.predict_proba(X_test)[:, 1]

        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred, best_params_log


def lr_factory():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])


VARIANTS = {
    "A0": (["neural_score"], lr_factory, False),
    "G1": (["neural_score"] + sum([[c, f"{c}_missing"] for c in GLOBAL_COLS], []), lr_factory, False),
    "G2": (["neural_score"] + sum([[c, f"{c}_missing"] for c in GLOBAL_COLS + V1V6_COLS], []), lr_factory, False),
    "H": (["neural_score"] + sum([[c, f"{c}_missing"] for c in GLOBAL_COLS + V1V6_COLS], []), None, True),
}


def confusion_counts(y, pred):
    tp = int(np.sum((pred == 1) & (y == 1))); fp = int(np.sum((pred == 1) & (y == 0)))
    fn = int(np.sum((pred == 0) & (y == 1))); tn = int(np.sum((pred == 0) & (y == 0)))
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else float("nan")
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, sensitivity=sensitivity, f1=f1)


def build_patient_index(patient_ids):
    order = np.argsort(patient_ids, kind="stable")
    sorted_pids = patient_ids[order]
    unique_pids, start = np.unique(sorted_pids, return_index=True)
    groups = np.split(order, start[1:])
    return dict(zip(unique_pids, groups)), unique_pids


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")  # FIX: full file, not core_measurements()
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    report = {}
    for i_diag, (model_cls, scp_code) in enumerate(DIAGNOSES):
        print(f"\n=== {model_cls} vs {scp_code} ===")
        X, feat_names = build_features(preds8, unig_full, model_cls)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)

        if i_diag == 0:
            print_g2_diagnostics(X, feat_names, y)

        variant_data = {}
        for name, (cols, factory, tune) in VARIANTS.items():
            prob, pred, best_params_log = fit_predict_oof(X[cols].to_numpy(), y, groups, factory, tune_gbm=tune)
            variant_data[name] = (prob, pred)
            if tune:
                print(f"  H best params per outer fold: {best_params_log}")

        a0_prob, a0_pred = variant_data["A0"]
        variant_results = {}
        for name in ["A0", "G1", "G2", "H"]:
            prob, pred = variant_data[name]
            cm = confusion_counts(y, pred)
            auprc = float(average_precision_score(y, prob))

            if name == "A0":
                fixed_miss = fixed_fa = broken_miss = broken_fa = 0
            else:
                a0_wrong_miss = (a0_pred == 0) & (y == 1)     # A0 missed it
                a0_wrong_fa = (a0_pred == 1) & (y == 0)        # A0 false-alarmed it
                a0_right_tp = (a0_pred == 1) & (y == 1)
                a0_right_tn = (a0_pred == 0) & (y == 0)
                fixed_miss = int(np.sum(a0_wrong_miss & (pred == 1)))
                fixed_fa = int(np.sum(a0_wrong_fa & (pred == 0)))
                broken_miss = int(np.sum(a0_right_tp & (pred == 0)))
                broken_fa = int(np.sum(a0_right_tn & (pred == 1)))

            net_point = (fixed_miss + fixed_fa) - (broken_miss + broken_fa)
            auprc_diff_point = auprc - float(average_precision_score(y, a0_prob))

            net_boot, auprc_diff_boot = [], []
            for idx in boot_index_sets:
                yy, pp, prd, a0p, a0pp = y[idx], prob[idx], pred[idx], a0_pred[idx], a0_prob[idx]
                fixed_s = np.sum((a0p != yy) & (prd == yy))
                broken_s = np.sum((a0p == yy) & (prd != yy))
                net_boot.append(fixed_s - broken_s)
                if 0 < yy.sum() < len(yy):
                    auprc_diff_boot.append(average_precision_score(yy, pp) - average_precision_score(yy, a0pp))
                else:
                    auprc_diff_boot.append(np.nan)

            net_ci = [float(np.nanpercentile(net_boot, 2.5)), float(np.nanpercentile(net_boot, 97.5))]
            auprc_diff_ci = [float(np.nanpercentile(auprc_diff_boot, 2.5)), float(np.nanpercentile(auprc_diff_boot, 97.5))]

            variant_results[name] = {
                **cm, "auprc": auprc,
                "fixed_miss": fixed_miss, "fixed_false_alarm": fixed_fa,
                "broken_miss": broken_miss, "broken_false_alarm": broken_fa,
                "net_point": int(net_point), "net_95ci": net_ci,
                "auprc_diff_point": float(auprc_diff_point), "auprc_diff_95ci": auprc_diff_ci,
            }
            print(f"  {name}: F1={cm['f1']:.4f} sens={cm['sensitivity']:.4f} prec={cm['precision']:.4f} "
                  f"AUPRC={auprc:.4f} | fixed(miss={fixed_miss},fa={fixed_fa}) "
                  f"broken(miss={broken_miss},fa={broken_fa}) NET={net_point} {net_ci} "
                  f"AUPRC_diff={auprc_diff_point:.4f} {auprc_diff_ci}")

        report[f"{model_cls}_vs_{scp_code}"] = variant_results

    with open("results/16_combiner_comparison.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote results/16_combiner_comparison.json")


if __name__ == "__main__":
    main()

"""System E: ontology-guided graded evidence (configs/gate_v2.yaml, PAPER_NOTES.md).

Design committed before this ran (see configs/gate_v2.yaml). Logistic
regression on the neural score plus ONLY the continuous measurements
kb/ontology/labels.csv's own description text links to that diagnosis.
Each measurement's term is coef * (raw_value - reference) * (1 - missing),
forced to exactly zero when missing, not merely small - plus a separate
missing-flag term the model may still use (reported separately). Reference
= median of that measurement among non-missing, disease-negative folds-1-8
records, fixed once per diagnosis before any per-fold fitting.

Folds 1-8 only. Comparison arms: A0, C (Phase 4's failed system, reused as-is
from results/19_phase4_rules.json - not recomputed), E, G (recomputed here
for per-record alignment), E-wrong (rotated ontology links), E-shuffled
(100 repeats). Pass marks: E vs A0 (net>0, ratio>=2, macro F1 beats 95/100
shuffled), E vs G (AUPRC not worse by >0.01), E vs E-wrong (reported only).
Per diagnosis AND pooled (same bootstrap draws summed/averaged across
diagnoses, not three separate intervals).
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import average_precision_score, f1_score

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
PHASE4_RESULTS = "results/19_phase4_rules.json"
N_BOOTSTRAP = 1000
N_SHUFFLES = 100

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]

# kb/ontology/labels.csv's own description text, verbatim mapping - see gate_v2.yaml
ONTOLOGY_FEATURES = {
    "1AVB": ["PR_Int_Global"],
    "CRBBB": ["QRS_Dur_Global", "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "S_Amp_V6"],
    "CLBBB": ["QRS_Dur_Global", "R_Amp_V1", "R_Amp_V6"],
}
WRONG_ROTATION = {"1AVB": "CRBBB", "CRBBB": "CLBBB", "CLBBB": "1AVB"}
ALL_CANDIDATE_COLS = sorted(set(sum(ONTOLOGY_FEATURES.values(), [])) | {"HR__Global"})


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
    return dict(TP=tp, FP=fp, FN=fn, TN=tn, precision=precision, sensitivity=sensitivity, f1=f1)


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
        test_mask = groups == k
        train_mask = ~test_mask
        X_train, y_train, g_train = X[train_mask], y[train_mask], groups[train_mask]
        X_test = X[test_mask]
        inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))
        inner_oof_prob = cross_val_predict(
            lr_pipeline_factory(), X_train, y_train, cv=inner_cv, groups=g_train,
            method="predict_proba", n_jobs=1,
        )[:, 1]
        threshold = best_f1_threshold(y_train, inner_oof_prob)
        model = lr_pipeline_factory()
        model.fit(X_train, y_train)
        test_prob = model.predict_proba(X_test)[:, 1]
        oof_prob[test_mask] = test_prob
        oof_pred[test_mask] = (test_prob >= threshold).astype(int)
    return oof_prob, oof_pred


def build_reference_values(unig8, y, cols):
    """Median of each column among non-missing, disease-NEGATIVE records, fixed once."""
    ref = {}
    neg = y == 0
    for col in cols:
        vals = unig8[col].to_numpy()
        missing = unig8[f"{col}_missing"].to_numpy().astype(bool)
        ok = neg & (~missing)
        ref[col] = float(np.median(vals[ok]))
    return ref


def build_E_matrix(unig8, neural_prob, cols, reference):
    """[logit(neural), deviation_1..k (zeroed if missing), missing_flag_1..k]."""
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    names = ["logit_neural"]
    for col in cols:
        vals = np.nan_to_num(unig8[col].to_numpy(), nan=0.0)  # filler is irrelevant: multiplied by 0 below when missing
        missing = unig8[f"{col}_missing"].to_numpy().astype(float)
        deviation = (vals - reference[col]) * (1 - missing)
        parts.append(deviation.reshape(-1, 1))
        names.append(f"{col}_deviation")
    for col in cols:
        missing = unig8[f"{col}_missing"].to_numpy().astype(float)
        parts.append(missing.reshape(-1, 1))
        names.append(f"{col}_missing")
    return np.hstack(parts), names


def build_G_matrix(unig8, neural_prob, cols):
    """G: plain LR on neural + raw value (nan->0) + missing flag, all 9 candidate measurements."""
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(unig8[col].to_numpy(), nan=0.0)
        missing = unig8[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def fixed_broken(a0_pred, pred, y):
    a0_wrong_miss = (a0_pred == 0) & (y == 1)
    a0_wrong_fa = (a0_pred == 1) & (y == 0)
    a0_right_tp = (a0_pred == 1) & (y == 1)
    a0_right_tn = (a0_pred == 0) & (y == 0)
    fixed_miss = int(np.sum(a0_wrong_miss & (pred == 1)))
    fixed_fa = int(np.sum(a0_wrong_fa & (pred == 0)))
    broken_miss = int(np.sum(a0_right_tp & (pred == 0)))
    broken_fa = int(np.sum(a0_right_tn & (pred == 1)))
    return fixed_miss, fixed_fa, broken_miss, broken_fa


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    # GLOBAL_COLS/V1V6_COLS matches reports/09 and script 16/19 - needed for G (all measurements)
    G_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
              "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
    cols = {}
    for col in sorted(set(G_COLS) | set(ALL_CANDIDATE_COLS)):
        vals = unig_full[col].reindex(preds8.index).to_numpy() if col in unig_full.columns else np.full(len(preds8), np.nan)
        cols[col] = vals
        cols[f"{col}_missing"] = np.isnan(vals).astype(int)
    unig8 = pd.DataFrame(cols, index=preds8.index)

    with open(PHASE4_RESULTS) as f:
        phase4 = json.load(f)["per_diagnosis"]

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    y_by_diag, neural_prob_by_diag = {}, {}
    a0_prob_by_diag, a0_pred_by_diag = {}, {}
    e_prob_by_diag, e_pred_by_diag = {}, {}
    g_prob_by_diag, g_pred_by_diag = {}, {}
    ew_prob_by_diag, ew_pred_by_diag = {}, {}
    e_shuffle_f1_by_diag = {}
    reference_by_diag = {}

    for model_cls, scp_code, name in DIAGNOSES:
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()
        y_by_diag[name] = y
        neural_prob_by_diag[name] = neural_prob

        a0_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)
        a0_prob_by_diag[name] = a0_prob
        a0_pred_by_diag[name] = a0_pred

        cols_e = ONTOLOGY_FEATURES[name]
        ref = build_reference_values(unig8, y, cols_e)
        reference_by_diag[name] = ref
        X_e, feat_names = build_E_matrix(unig8, neural_prob, cols_e, ref)
        e_prob, e_pred = fit_lr_oof_nested(X_e, y, groups)
        e_prob_by_diag[name] = e_prob
        e_pred_by_diag[name] = e_pred

        X_g = build_G_matrix(unig8, neural_prob, G_COLS)
        g_prob, g_pred = fit_lr_oof_nested(X_g, y, groups)
        g_prob_by_diag[name] = g_prob
        g_pred_by_diag[name] = g_pred

        print(f"=== {name}: E features = {feat_names} ===")
        pipe = lr_pipeline_factory()
        pipe.fit(X_e, y)
        scaler, lr = pipe.named_steps["scale"], pipe.named_steps["lr"]
        coefs_scaled = lr.coef_[0]
        coefs_raw = coefs_scaled / scaler.scale_
        for fn, cr in zip(feat_names, coefs_raw):
            print(f"  {fn:24s} raw-unit coefficient (log-odds per unit): {cr:+.5f}")
        print(f"  reference values: {ref}")

    for model_cls, scp_code, name in DIAGNOSES:
        y = y_by_diag[name]
        other_name = WRONG_ROTATION[name]
        cols_wrong = ONTOLOGY_FEATURES[other_name]
        ref_wrong = build_reference_values(unig8, y, cols_wrong)  # reference uses THIS diagnosis's y (deliberately wrong set, still fixed before fitting)
        X_ew, _ = build_E_matrix(unig8, neural_prob_by_diag[name], cols_wrong, ref_wrong)
        ew_prob, ew_pred = fit_lr_oof_nested(X_ew, y, groups)
        ew_prob_by_diag[name] = ew_prob
        ew_pred_by_diag[name] = ew_pred

        shuffle_f1s = []
        for s in range(N_SHUFFLES):
            rng = np.random.RandomState(2000 + s)
            folds = np.unique(groups)
            oof_pred_s = np.zeros(len(y), dtype=int)
            cols_e = ONTOLOGY_FEATURES[name]
            ref = reference_by_diag[name]
            X_e, _ = build_E_matrix(unig8, neural_prob_by_diag[name], cols_e, ref)
            for k in folds:
                test_mask = groups == k
                train_mask = ~test_mask
                y_fit = y[train_mask].copy()
                rng.shuffle(y_fit)
                g_train = groups[train_mask]
                inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))
                inner_oof_prob = cross_val_predict(
                    lr_pipeline_factory(), X_e[train_mask], y_fit, cv=inner_cv, groups=g_train,
                    method="predict_proba", n_jobs=1,
                )[:, 1]
                threshold = best_f1_threshold(y_fit, inner_oof_prob)
                model = lr_pipeline_factory()
                model.fit(X_e[train_mask], y_fit)
                test_prob = model.predict_proba(X_e[test_mask])[:, 1]
                oof_pred_s[test_mask] = (test_prob >= threshold).astype(int)
            shuffle_f1s.append(f1_score(y, oof_pred_s))
        e_shuffle_f1_by_diag[name] = shuffle_f1s
        print(f"{name}: E-shuffled done ({N_SHUFFLES} repeats)")

    # ---- per-diagnosis metrics + bootstrap ----
    report = {}
    macro_f1_E = []
    macro_f1_shuffle_runs = np.zeros(N_SHUFFLES)
    pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in ["E"]}
    pooled_auprc_diff_vs_G_boot = []
    pooled_auprc_diff_vs_Ewrong_boot = []

    for model_cls, scp_code, name in DIAGNOSES:
        y = y_by_diag[name]
        a0_prob, a0_pred = a0_prob_by_diag[name], a0_pred_by_diag[name]
        e_prob, e_pred = e_prob_by_diag[name], e_pred_by_diag[name]
        g_prob, g_pred = g_prob_by_diag[name], g_pred_by_diag[name]
        ew_prob, ew_pred = ew_prob_by_diag[name], ew_pred_by_diag[name]

        diag_out = {}
        for sysname, (prob, pred, ref_prob, ref_pred) in {
            "A0": (a0_prob, a0_pred, None, None),
            "E": (e_prob, e_pred, a0_prob, a0_pred),
            "G": (g_prob, g_pred, a0_prob, a0_pred),
            "E_wrong": (ew_prob, ew_pred, a0_prob, a0_pred),
        }.items():
            cm = confusion_counts(y, pred)
            auprc = float(average_precision_score(y, prob))
            if ref_pred is None:
                fixed_miss = fixed_fa = broken_miss = broken_fa = 0
                net_ci = [0.0, 0.0]
            else:
                fixed_miss, fixed_fa, broken_miss, broken_fa = fixed_broken(ref_pred, pred, y)
                net_boot = []
                for idx in boot_index_sets:
                    yy, prd, rp = y[idx], pred[idx], ref_pred[idx]
                    fixed_s = np.sum((rp != yy) & (prd == yy))
                    broken_s = np.sum((rp == yy) & (prd != yy))
                    net_boot.append(fixed_s - broken_s)
                net_ci = [float(np.percentile(net_boot, 2.5)), float(np.percentile(net_boot, 97.5))]
                if sysname == "E":
                    pooled_net_boot["E"] += np.array(net_boot)
            net_point = (fixed_miss + fixed_fa) - (broken_miss + broken_fa)
            diag_out[sysname] = {
                **cm, "auprc": auprc,
                "fixed_miss": fixed_miss, "fixed_false_alarm": fixed_fa,
                "broken_miss": broken_miss, "broken_false_alarm": broken_fa,
                "net_point": int(net_point), "net_95ci": net_ci,
            }
            print(f"{name} {sysname}: F1={cm['f1']:.4f} sens={cm['sensitivity']:.4f} prec={cm['precision']:.4f} "
                  f"AUPRC={auprc:.4f} NET={net_point} {net_ci}")

        # E vs G AUPRC diff, bootstrap
        auprc_diff_EG_boot = []
        auprc_diff_EEw_boot = []
        for idx in boot_index_sets:
            yy = y[idx]
            if 0 < yy.sum() < len(yy):
                auprc_diff_EG_boot.append(average_precision_score(yy, e_prob[idx]) - average_precision_score(yy, g_prob[idx]))
                auprc_diff_EEw_boot.append(average_precision_score(yy, e_prob[idx]) - average_precision_score(yy, ew_prob[idx]))
            else:
                auprc_diff_EG_boot.append(np.nan)
                auprc_diff_EEw_boot.append(np.nan)
        diag_out["auprc_diff_E_vs_G"] = {
            "point": float(diag_out["E"]["auprc"] - diag_out["G"]["auprc"]),
            "ci95": [float(np.nanpercentile(auprc_diff_EG_boot, 2.5)), float(np.nanpercentile(auprc_diff_EG_boot, 97.5))],
        }
        diag_out["auprc_diff_E_vs_Ewrong"] = {
            "point": float(diag_out["E"]["auprc"] - diag_out["E_wrong"]["auprc"]),
            "ci95": [float(np.nanpercentile(auprc_diff_EEw_boot, 2.5)), float(np.nanpercentile(auprc_diff_EEw_boot, 97.5))],
        }
        pooled_auprc_diff_vs_G_boot.append(auprc_diff_EG_boot)
        pooled_auprc_diff_vs_Ewrong_boot.append(auprc_diff_EEw_boot)

        diag_out["E_shuffle_f1_distribution"] = e_shuffle_f1_by_diag[name]
        diag_out["C_from_phase4"] = phase4[name]["C"]
        diag_out["reference_values"] = reference_by_diag[name]
        diag_out["ontology_features"] = ONTOLOGY_FEATURES[name]

        report[name] = diag_out
        macro_f1_E.append(diag_out["E"]["f1"])
        macro_f1_shuffle_runs += np.array(e_shuffle_f1_by_diag[name]) / len(DIAGNOSES)

    # ---- pooled ----
    macro_f1_E_mean = float(np.mean(macro_f1_E))
    n_shuffle_beaten = int(np.sum(macro_f1_E_mean > macro_f1_shuffle_runs))
    pooled_net_E = pooled_net_boot["E"]
    pooled_net_ci = [float(np.percentile(pooled_net_E, 2.5)), float(np.percentile(pooled_net_E, 97.5))]
    pooled_fixed_total = sum(report[n]["E"]["fixed_miss"] + report[n]["E"]["fixed_false_alarm"] for n in ["1AVB", "CRBBB", "CLBBB"])
    pooled_broken_total = sum(report[n]["E"]["broken_miss"] + report[n]["E"]["broken_false_alarm"] for n in ["1AVB", "CRBBB", "CLBBB"])
    pooled_ratio = pooled_fixed_total / pooled_broken_total if pooled_broken_total else float("inf")

    pooled_auprc_diff_EG = np.nanmean(np.array(pooled_auprc_diff_vs_G_boot), axis=0)
    pooled_auprc_diff_EG_ci = [float(np.nanpercentile(pooled_auprc_diff_EG, 2.5)), float(np.nanpercentile(pooled_auprc_diff_EG, 97.5))]
    pooled_auprc_diff_EEw = np.nanmean(np.array(pooled_auprc_diff_vs_Ewrong_boot), axis=0)
    pooled_auprc_diff_EEw_ci = [float(np.nanpercentile(pooled_auprc_diff_EEw, 2.5)), float(np.nanpercentile(pooled_auprc_diff_EEw, 97.5))]

    gate_eval = {"per_diagnosis": {}, "pooled": {}}
    overall_pass_vs_a0 = True
    overall_pass_vs_g = True
    for name in ["1AVB", "CRBBB", "CLBBB"]:
        d = report[name]
        net_above_zero = d["E"]["net_95ci"][0] > 0
        ft = d["E"]["fixed_miss"] + d["E"]["fixed_false_alarm"]
        bt = d["E"]["broken_miss"] + d["E"]["broken_false_alarm"]
        ratio = ft / bt if bt else float("inf")
        ratio_ok = ratio >= 2.0
        auprc_diff_g_ok = d["auprc_diff_E_vs_G"]["ci95"][0] >= -0.01
        gate_eval["per_diagnosis"][name] = {
            "net_interval_above_zero": net_above_zero, "net_95ci": d["E"]["net_95ci"],
            "fixed_total": ft, "broken_total": bt, "ratio": ratio, "ratio_ok": ratio_ok,
            "auprc_diff_vs_G": d["auprc_diff_E_vs_G"], "auprc_diff_vs_G_ok": auprc_diff_g_ok,
        }
        overall_pass_vs_a0 = overall_pass_vs_a0 and net_above_zero and ratio_ok
        overall_pass_vs_g = overall_pass_vs_g and auprc_diff_g_ok

    macro_f1_pass = n_shuffle_beaten >= 95
    gate_eval["pooled"] = {
        "net_95ci": pooled_net_ci, "net_above_zero": pooled_net_ci[0] > 0,
        "fixed_total": pooled_fixed_total, "broken_total": pooled_broken_total,
        "ratio": pooled_ratio, "ratio_ok": pooled_ratio >= 2.0,
        "macro_f1_E": macro_f1_E_mean, "shuffle_runs_beaten": n_shuffle_beaten, "macro_f1_pass": macro_f1_pass,
        "auprc_diff_vs_G": {"point": float(np.nanmean(pooled_auprc_diff_EG)), "ci95": pooled_auprc_diff_EG_ci},
        "auprc_diff_vs_G_ok": pooled_auprc_diff_EG_ci[0] >= -0.01,
        "auprc_diff_vs_Ewrong": {"point": float(np.nanmean(pooled_auprc_diff_EEw)), "ci95": pooled_auprc_diff_EEw_ci},
    }
    gate_eval["overall_pass_vs_A0"] = overall_pass_vs_a0 and macro_f1_pass
    gate_eval["overall_pass_vs_G"] = overall_pass_vs_g and (pooled_auprc_diff_EG_ci[0] >= -0.01)

    out = {"per_diagnosis": report, "gate_evaluation": gate_eval}
    with open("results/20_system_e.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\nWrote results/20_system_e.json")
    print(json.dumps(gate_eval, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()

"""Phase 4: build the rules (folds 1-8 only, fold 9/10 never touched).

Follows ECG_Build_Plan_and_Checklist.pdf Phase 4 + Phase 5's system table,
adapted per Parth's instruction: the gate uses CV on folds 1-8 (configs/gate.yaml),
not the fold-9 pilot (fold 9 is now locked, same as fold 10).

Design decision recorded here and in PAPER_NOTES.md: the PDF's Phase 3.2 OOF
scheme (hold out {1,2},{3,4},{5,6},{7,8} in turn) was written for retraining a
neural net per fold-pair. We never retrain a neural net (Ribeiro model is fixed,
pretrained, never trained on PTB-XL) - the thing being learned out-of-fold here
is the rule tree and the small combiners, same as script 16's G1/G2/H. For
apples-to-apples comparison with G1/G2/H (already reported, reports/09), this
script reuses that same leave-one-fold-out (8 outer folds) scheme rather than
switching to 4 fold-pairs.

Eight systems (Phase 5's table): A0, B, C, D, E, F, G, H.
  A0 - neural score alone (reused from script 16)
  B  - rule evidence alone, thresholded (no neural)
  C  - MAIN SYSTEM: final log-odds = b0 + b1*logit(neural_prob) + b2*rule_evidence
  D  - same as C but the tree is learned on SHUFFLED labels (100 repeats) -
       null distribution, also used for the gate's "beats 95/100 shuffled" test
  E  - same as C but using a DIFFERENT diagnosis's rule evidence (wrong rule)
  F  - same as C but rule_evidence comes from the fixed PUBLISHED cutoff,
       not a learned tree
  G  - = G2 from results/16_combiner_comparison.json (LR on neural + raw
       PR/QRS/HR/V1/V6 measurements)
  H  - = H from results/16_combiner_comparison.json (tuned gradient boosting,
       same inputs as G)

Rule = small decision tree on measurements only, depth 1 for 1AVB, depth<=3 for
CLBBB/CRBBB, min 20 records/leaf (PDF 4.1). Each leaf's evidence =
log[(n_disease_in_leaf+1)/(n_disease_total+2) / (n_nodisease_in_leaf+1)/(n_nodisease_total+2)]
(add-one smoothed log-odds, PDF 4.3). A record whose input measurement(s) are
missing gets evidence 0, not a leaf assignment - "missing means unknown".
"""
import json
import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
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
G2_RESULTS = "results/16_combiner_comparison.json"
N_BOOTSTRAP = 1000
N_SHUFFLES = 100

# model_cls = Ribeiro output column; scp_code = PTB-XL label; name = short name used in tables
DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
CANDIDATE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global",
                  "R_Amp_V1", "S_Amp_V1", "Rp_Amp_V1", "R_Amp_V6", "S_Amp_V6", "Q_Amp_V6"]
TREE_DEPTH = {"1AVB": 1, "CRBBB": 3, "CLBBB": 3}
MIN_LEAF = 20

PUBLISHED = {
    # column, operator (">=" fires the rule), threshold, chunk_id or None
    "1AVB": dict(col="PR_Int_Global", op=">=", threshold=200.0,
                 chunk="Heart_Block_1st.diagnostic#definition-table-3-of-source-guideline",
                 source="2018 ACC/AHA/HRS bradycardia guideline"),
    "CRBBB": dict(col="QRS_Dur_Global", op=">=", threshold=120.0,
                  chunk="RBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults",
                  source="2009 AHA/ACCF/HRS Part III"),
    "CLBBB": dict(col="QRS_Dur_Global", op=">=", threshold=120.0,
                  chunk="LBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults",
                  source="2009 AHA/ACCF/HRS Part III"),
}
# E: wrong rule = apply a different diagnosis's tree to this one (rotation)
WRONG_ROTATION = {"1AVB": "CRBBB", "CRBBB": "CLBBB", "CLBBB": "1AVB"}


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


def leaf_evidence_table(tree, X_train_vals, y_train, missing_mask_train):
    """Per-leaf add-one-smoothed log-odds, fit on non-missing training rows only."""
    ok = ~missing_mask_train
    leaf_id = tree.apply(X_train_vals[ok])
    y_ok = y_train[ok]
    n_disease_total = int(y_ok.sum())
    n_nodisease_total = int((1 - y_ok).sum())
    table = {}
    for leaf in np.unique(leaf_id):
        in_leaf = leaf_id == leaf
        n_d = int(y_ok[in_leaf].sum())
        n_nd = int((1 - y_ok[in_leaf]).sum())
        p_d = (n_d + 1) / (n_disease_total + 2)
        p_nd = (n_nd + 1) / (n_nodisease_total + 2)
        table[int(leaf)] = float(np.log(p_d / p_nd))
    return table


def evidence_scores(tree, X_vals, missing_mask, table):
    leaf_id = tree.apply(X_vals)
    ev = np.array([table.get(int(l), 0.0) for l in leaf_id])
    ev[missing_mask] = 0.0
    return ev


def fit_tree_and_evidence_oof(X_raw, missing_any, y, groups, depth, shuffle_rng=None):
    """Leave-one-fold-out: fit a small tree on training part, score held-out part.
    If shuffle_rng is given, y_train is shuffled (within the training part) before fitting
    the tree (D: null/shuffled-rule control) - the combiner is still fit on real y later.
    Returns: oof_evidence (record-aligned), per-fold trees+tables (for inspection/export).
    """
    folds = np.unique(groups)
    oof_evidence = np.zeros(len(y))
    fold_trees = {}
    for k in folds:
        test_mask = groups == k
        train_mask = ~test_mask
        X_train, y_train, miss_train = X_raw[train_mask], y[train_mask], missing_any[train_mask]
        X_test, miss_test = X_raw[test_mask], missing_any[test_mask]

        y_fit = y_train.copy()
        if shuffle_rng is not None:
            shuffle_rng.shuffle(y_fit)

        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=MIN_LEAF, random_state=42)
        ok = ~miss_train
        tree.fit(X_train[ok], y_fit[ok])
        table = leaf_evidence_table(tree, X_train, y_fit, miss_train)

        oof_evidence[test_mask] = evidence_scores(tree, X_test, miss_test, table)
        fold_trees[int(k)] = (tree, table)
    return oof_evidence, fold_trees


def published_evidence_oof(unig8, col, op, threshold, y, groups):
    """Same add-one-smoothed log-odds machinery, but the 'leaf' is the fixed published
    cutoff (fires / doesn't fire) instead of a learned tree - counts refit per training fold."""
    vals = unig8[col].to_numpy()
    missing = unig8[f"{col}_missing"].to_numpy().astype(bool)
    fires = (vals >= threshold) if op == ">=" else (vals <= threshold)
    folds = np.unique(groups)
    oof_evidence = np.zeros(len(y))
    for k in folds:
        test_mask = groups == k
        train_mask = ~test_mask
        ok = ~missing[train_mask]
        y_train, fires_train = y[train_mask][ok], fires[train_mask][ok]
        n_d = int(y_train.sum()); n_nd = int((1 - y_train).sum())
        for state in (True, False):
            in_state = fires_train == state
            p_d = (int(y_train[in_state].sum()) + 1) / (n_d + 2)
            p_nd = (int((1 - y_train[in_state]).sum()) + 1) / (n_nd + 2)
            ev = float(np.log(p_d / p_nd))
            sel = test_mask & (fires == state) & (~missing)
            oof_evidence[sel] = ev
        oof_evidence[test_mask & missing] = 0.0
    return oof_evidence, fires, missing


def lr_pipeline_factory():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])


def fit_lr_oof_nested(X, y, groups):
    """Leave-one-fold-out logistic regression; threshold chosen by nested inner GroupKFold
    CV strictly inside each outer fold's training part (same scheme as script 16's
    fit_predict_oof) - never picks the threshold by looking at the training fold's own
    in-sample fitted probabilities."""
    folds = np.unique(groups)
    oof_prob = np.zeros(len(y))
    oof_pred = np.zeros(len(y), dtype=int)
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


def fit_combiner_oof(neural_prob, rule_evidence, y, groups):
    """2-feature logistic regression per PDF 5: b0 + b1*logit(neural_prob) + b2*rule_evidence."""
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    X = np.column_stack([logit_p, rule_evidence])
    return fit_lr_oof_nested(X, y, groups)


def rule_only_oof(rule_evidence, y, groups):
    """Threshold the (already out-of-fold) evidence score directly - no further model fit,
    so the nested-inner-nested-fold refitting used for A0/C/D/E/F does not apply here.
    The threshold itself is still chosen via inner GroupKFold so it is not picked by looking
    at the exact training sample it will be judged against."""
    folds = np.unique(groups)
    oof_pred = np.zeros(len(y), dtype=int)
    for k in folds:
        test_mask = groups == k
        train_mask = ~test_mask
        g_train = groups[train_mask]
        inner_cv = GroupKFold(n_splits=len(np.unique(g_train)))
        inner_thresholds = []
        for inner_train_idx, inner_test_idx in inner_cv.split(rule_evidence[train_mask], y[train_mask], g_train):
            inner_thresholds.append(best_f1_threshold(y[train_mask][inner_train_idx], rule_evidence[train_mask][inner_train_idx]))
        threshold = float(np.median(inner_thresholds))
        oof_pred[test_mask] = (rule_evidence[test_mask] >= threshold).astype(int)
    return oof_pred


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


def paired_bootstrap(y, prob, pred, a0_prob, a0_pred, boot_index_sets):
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
    return net_ci, auprc_diff_ci


def main():
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig_full = load_source(PTBXLPLUS_DIR, "unig")
    groups = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()

    # build raw feature matrix + missing flags, aligned to preds8.index
    cols = {}
    for col in CANDIDATE_COLS:
        vals = unig_full[col].reindex(preds8.index).to_numpy() if col in unig_full.columns else np.full(len(preds8), np.nan)
        cols[col] = vals
        cols[f"{col}_missing"] = np.isnan(vals).astype(int)
    unig8 = pd.DataFrame(cols, index=preds8.index)
    X_raw = np.nan_to_num(unig8[CANDIDATE_COLS].to_numpy(), nan=0.0)
    missing_any = (unig8[[f"{c}_missing" for c in CANDIDATE_COLS]].to_numpy().sum(axis=1) > 0)

    with open(G2_RESULTS) as f:
        g2h_report = json.load(f)

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    y_by_diag = {}
    neural_prob_by_diag = {}
    a0_pred_by_diag = {}
    a0_prob_by_diag = {}
    learned_evidence_by_diag = {}
    learned_trees_by_diag = {}
    report = {}
    rules_plain = {}

    for model_cls, scp_code, name in DIAGNOSES:
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()
        y_by_diag[name] = y
        neural_prob_by_diag[name] = neural_prob

        # A0 (reuse exact fit from script 16's output file - same CV, same data)
        a0 = g2h_report[f"{model_cls}_vs_{scp_code}"]["A0"]

        # --- learned tree (rule), out-of-fold ---
        evidence, fold_trees = fit_tree_and_evidence_oof(X_raw, missing_any, y, groups, TREE_DEPTH[name])
        learned_evidence_by_diag[name] = evidence
        learned_trees_by_diag[name] = fold_trees

        print(f"\n=== {name} ({model_cls} vs {scp_code}) ===")
        for k, (tree, table) in fold_trees.items():
            n_nodes = tree.tree_.node_count
            print(f"  fold {k}: tree nodes={n_nodes}, leaf evidence={table}")

        rules_plain[name] = fold_trees  # for rules.md generation later

    # need A0 pred (binary) per diagnosis for fixed/broken bookkeeping - reread from preds via threshold
    for model_cls, scp_code, name in DIAGNOSES:
        y = y_by_diag[name]
        neural_prob = neural_prob_by_diag[name]
        # recompute A0 (LR on neural_score alone) out-of-fold, same nested-threshold scheme
        # as script 16, so A0's per-record predictions are available here for fixed/broken
        # bookkeeping (script 16 only saved the aggregate confusion counts, not per-record).
        a0_oof_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups)
        a0_pred_by_diag[name] = a0_pred
        a0_prob_by_diag[name] = a0_oof_prob

    # verify our recomputed A0 matches script 16's saved confusion counts (sanity check)
    for model_cls, scp_code, name in DIAGNOSES:
        y = y_by_diag[name]
        a0_pred = a0_pred_by_diag[name]
        cm = confusion_counts(y, a0_pred)
        saved = g2h_report[f"{model_cls}_vs_{scp_code}"]["A0"]
        if abs(cm["f1"] - saved["f1"]) > 1e-6:
            print(f"WARNING: recomputed A0 F1 ({cm['f1']:.4f}) != script16 saved A0 F1 ({saved['f1']:.4f}) for {name}")

    all_results = {}
    macro_f1_C = []
    macro_f1_D_runs = np.zeros(N_SHUFFLES)

    for model_cls, scp_code, name in DIAGNOSES:
        y = y_by_diag[name]
        neural_prob = neural_prob_by_diag[name]
        a0_pred = a0_pred_by_diag[name]
        a0_prob = a0_prob_by_diag[name]
        evidence_learned = learned_evidence_by_diag[name]

        variants = {}

        # A0
        prob, pred = a0_prob, a0_pred
        variants["A0"] = (prob, pred)

        # B: rule only
        pred_B = rule_only_oof(evidence_learned, y, groups)
        variants["B"] = (evidence_learned, pred_B)  # prob surrogate = evidence (monotone, for AUPRC)

        # C: neural + learned rule (MAIN)
        prob_C, pred_C = fit_combiner_oof(neural_prob, evidence_learned, y, groups)
        variants["C"] = (prob_C, pred_C)

        # D: neural + shuffled rule, 100 repeats
        shuffle_f1s = []
        d_example_prob, d_example_pred = None, None
        for s in range(N_SHUFFLES):
            rng = np.random.RandomState(1000 + s)
            ev_shuffled, _ = fit_tree_and_evidence_oof(X_raw, missing_any, y, groups, TREE_DEPTH[name], shuffle_rng=rng)
            prob_D, pred_D = fit_combiner_oof(neural_prob, ev_shuffled, y, groups)
            shuffle_f1s.append(f1_score(y, pred_D))
            if s == 0:
                d_example_prob, d_example_pred = prob_D, pred_D
        variants["D"] = (d_example_prob, d_example_pred)  # first shuffle kept as the representative row
        macro_f1_D_runs_diag = np.array(shuffle_f1s)

        # E: wrong rule (another diagnosis's evidence)
        other_name = WRONG_ROTATION[name]
        evidence_wrong = learned_evidence_by_diag[other_name]
        prob_E, pred_E = fit_combiner_oof(neural_prob, evidence_wrong, y, groups)
        variants["E"] = (prob_E, pred_E)

        # F: neural + published cutoff
        pub = PUBLISHED[name]
        evidence_pub, fires_pub, missing_pub = published_evidence_oof(unig8, pub["col"], pub["op"], pub["threshold"], y, groups)
        prob_F, pred_F = fit_combiner_oof(neural_prob, evidence_pub, y, groups)
        variants["F"] = (prob_F, pred_F)

        # G, H: pulled straight from script 16 (G2, H) - same CV scheme, already computed
        g_source = g2h_report[f"{model_cls}_vs_{scp_code}"]["G2"]
        h_source = g2h_report[f"{model_cls}_vs_{scp_code}"]["H"]

        diag_results = {}
        for vname in ["A0", "B", "C", "D", "E", "F"]:
            prob, pred = variants[vname]
            cm = confusion_counts(y, pred)
            try:
                auprc = float(average_precision_score(y, prob))
            except Exception:
                auprc = float("nan")
            if vname == "A0":
                fixed_miss = fixed_fa = broken_miss = broken_fa = 0
                net_ci = [0.0, 0.0]; auprc_diff_ci = [0.0, 0.0]
            else:
                fixed_miss, fixed_fa, broken_miss, broken_fa = fixed_broken(a0_pred, pred, y)
                net_ci, auprc_diff_ci = paired_bootstrap(y, prob, pred, a0_prob, a0_pred, boot_index_sets)
            net_point = (fixed_miss + fixed_fa) - (broken_miss + broken_fa)
            auprc_diff_point = auprc - float(average_precision_score(y, a0_prob)) if vname != "A0" else 0.0
            diag_results[vname] = {
                **cm, "auprc": auprc,
                "fixed_miss": fixed_miss, "fixed_false_alarm": fixed_fa,
                "broken_miss": broken_miss, "broken_false_alarm": broken_fa,
                "net_point": int(net_point), "net_95ci": net_ci,
                "auprc_diff_point": float(auprc_diff_point), "auprc_diff_95ci": auprc_diff_ci,
            }
            print(f"  {name} {vname}: F1={cm['f1']:.4f} sens={cm['sensitivity']:.4f} prec={cm['precision']:.4f} "
                  f"AUPRC={auprc:.4f} fixed(m={fixed_miss},fa={fixed_fa}) broken(m={broken_miss},fa={broken_fa}) "
                  f"NET={net_point} {net_ci}")

        diag_results["G"] = g_source
        diag_results["H"] = h_source
        diag_results["D_shuffle_f1_distribution"] = shuffle_f1s
        diag_results["published_cutoff"] = {
            "column": pub["col"], "operator": pub["op"], "threshold": pub["threshold"],
            "guideline_chunk_id": pub["chunk"], "guideline_source": pub["source"],
            "n_fires_folds1to8": int(fires_pub.sum()), "n_missing_folds1to8": int(missing_pub.sum()),
        }
        all_results[name] = diag_results
        macro_f1_C.append(diag_results["C"]["f1"])
        macro_f1_D_runs += macro_f1_D_runs_diag / len(DIAGNOSES)

    macro_f1_C_mean = float(np.mean(macro_f1_C))
    n_D_beaten = int(np.sum(macro_f1_C_mean > macro_f1_D_runs))

    # gate criteria, from configs/gate.yaml, applied to C vs A0 (folds 1-8 CV)
    gate_eval = {}
    overall_pass = True
    for name in ["1AVB", "CRBBB", "CLBBB"]:
        c = all_results[name]["C"]
        net_above_zero = c["net_95ci"][0] > 0
        fixed_total = c["fixed_miss"] + c["fixed_false_alarm"]
        broken_total = c["broken_miss"] + c["broken_false_alarm"]
        ratio = fixed_total / broken_total if broken_total > 0 else float("inf")
        ratio_ok = ratio >= 2.0
        gate_eval[name] = {
            "net_interval_above_zero": net_above_zero, "net_95ci": c["net_95ci"],
            "fixed_total": fixed_total, "broken_total": broken_total,
            "fixed_to_broken_ratio": ratio, "ratio_at_least_2": ratio_ok,
        }
        overall_pass = overall_pass and net_above_zero and ratio_ok

    macro_f1_pass = n_D_beaten >= 95
    overall_pass = overall_pass and macro_f1_pass
    gate_eval["macro_f1_C"] = macro_f1_C_mean
    gate_eval["macro_f1_D_shuffled_runs_beaten"] = n_D_beaten
    gate_eval["macro_f1_pass"] = macro_f1_pass
    gate_eval["overall_pass"] = overall_pass

    out = {"per_diagnosis": all_results, "gate_evaluation": gate_eval}
    with open("results/19_phase4_rules.json", "w") as f:
        json.dump(out, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print("\nWrote results/19_phase4_rules.json")
    print(f"\nGATE RESULT: macro_f1_C={macro_f1_C_mean:.4f}, beats {n_D_beaten}/100 shuffled runs, "
          f"overall_pass={overall_pass}")
    for name in ["1AVB", "CRBBB", "CLBBB"]:
        print(f"  {name}: {gate_eval[name]}")

    # --- export tree structures for rules.md ---
    tree_export = {}
    for name in ["1AVB", "CRBBB", "CLBBB"]:
        fold_trees = learned_trees_by_diag[name]
        tree_export[name] = []
        for k, (tree, table) in fold_trees.items():
            t = tree.tree_
            nodes = []
            for i in range(t.node_count):
                if t.children_left[i] == t.children_right[i]:  # leaf
                    nodes.append({"node": i, "leaf": True, "evidence": table.get(i, 0.0),
                                   "n_samples": int(t.n_node_samples[i])})
                else:
                    nodes.append({"node": i, "leaf": False,
                                   "feature": CANDIDATE_COLS[t.feature[i]],
                                   "threshold": float(t.threshold[i]),
                                   "left": int(t.children_left[i]), "right": int(t.children_right[i])})
            tree_export[name].append({"fold": k, "nodes": nodes})
    with open("results/19_phase4_trees.json", "w") as f:
        json.dump(tree_export, f, indent=2)
    print("Wrote results/19_phase4_trees.json")


if __name__ == "__main__":
    main()

"""The final test, split into two steps per Parth's ordering correction:

  --mode freeze --tag <tag> --fit-folds 1,2,3,4,5,6,7,8
      Fits every system ONCE on FIT_FOLDS combined. Reads FIT_FOLDS only -
      never touches, imports, or needs anything about the test folds.
      Saves every fitted model/coefficient/threshold to
      results/freeze/<tag>/*.joblib, plus a manifest.json with per-file
      sha256 checksums, the git commit, package versions, and the exact
      feature lists. This is the step that gets tagged `frozen-v1` in git,
      BEFORE folds 9/10 are ever unlocked - freezing and scoring are now
      two separate commands precisely so the freeze can be committed and
      tagged first, with nothing left to decide afterward.

  --mode score --tag <tag> --test-folds 7,8 [--allow-fold9 --allow-fold10]
      Loads the saved files for <tag>, re-verifies their checksums, and
      scores them on TEST_FOLDS. Fits nothing - every number here comes
      from objects already frozen in the first step. --allow-fold9/10 are
      required, explicit, separate flags (not implied by --mode) for the
      one real run that actually needs them.

H's hyperparameters: the "Freezing procedure" table's original rule (modal
value of the 8 original per-fold grid searches) cannot be followed - those
searches' best_params_ were never saved to disk, only their predictions.
--mode freeze instead runs ONE grid search, inside FIT_FOLDS via nested
GroupKFold, at freeze time, and saves the result. This supersedes the
"modal of 8" rule; both the result and this change are saved in the
manifest, not glossed over.
"""
import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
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
# Folds 9/10 sources: generated for real by scripts/32, 33, 34 (the
# tested extension scripts), not present (or not present in full, for
# Ribeiro's fold 9 only) in the folds-1-8(-9) files above. Picked by
# load_fit_frame whenever 9 or 10 is in the requested folds - using the
# old files for a 9/10 request would silently drop fold 10 entirely
# (RIBEIRO_CSV's name says folds1to9, not folds1to10) or score against
# a training-time file that was never meant to cover folds 9/10 at all.
RIBEIRO_CSV_910 = "results/32_ribeiro_predictions_folds910.csv"
RESNET_CSV_910 = "results/33_resnet_predictions_folds910.csv"
WAVE_CSV_910 = "results/34_wave_model_predictions_folds910.csv"
# Known PTB-XL fold sizes (professor's third review, 2026-12-27, item 3):
# checked against every folds-9/10 source, not just one. Module-level, not
# a literal inside the check function, so a test harness can point them at
# a different, self-consistent value for a synthetic (non-fold-9/10) input
# without touching the real check used for the real run.
FOLD9_EXPECTED_N = 2183
FOLD10_EXPECTED_N = 2198


class SourceIntegrityError(Exception):
    pass


def verify_source_integrity(source_name, sub, folds):
    """Stops the run if this one source (Ribeiro/ResNet/wave predictions,
    all of which carry their own strat_fold column) doesn't look like
    exactly what it should for the requested folds: no duplicate ecg_id,
    and - whenever fold 9 or 10 is requested - exactly the known PTB-XL
    fold size for each of them. Raises, not just logs - a failed check
    here must stop the run, not be noticed afterward."""
    if not sub.index.is_unique:
        dupes = sub.index[sub.index.duplicated()].unique().tolist()
        raise SourceIntegrityError(f"{source_name}: duplicate ecg_id in loaded rows: {dupes[:10]}")
    if 9 in folds:
        n9 = int((sub["strat_fold"] == 9).sum())
        if n9 != FOLD9_EXPECTED_N:
            raise SourceIntegrityError(f"{source_name}: fold 9 has {n9} records, expected {FOLD9_EXPECTED_N}")
    if 10 in folds:
        n10 = int((sub["strat_fold"] == 10).sum())
        if n10 != FOLD10_EXPECTED_N:
            raise SourceIntegrityError(f"{source_name}: fold 10 has {n10} records, expected {FOLD10_EXPECTED_N}")


def verify_coverage(source_name, required_ids, available_index):
    """Stops the run if a join is about to silently invent 'missing' data
    for an id that was never in the source at all (reindex() does not
    raise on this by itself - it just produces NaN, indistinguishable
    from a genuinely missing measurement). Use for sources that are
    specifically generated for exactly the requested ids (predictions,
    PTB-XL's own metadata) - NOT for Uni-G, which is a third-party table
    already documented to be missing a handful of records entirely
    (final_test_plan.md: "4 records already known to be absent from
    Uni-G's output entirely" on folds 1-8) - see verify_bounded_coverage."""
    missing = set(required_ids) - set(available_index)
    if missing:
        raise SourceIntegrityError(
            f"{source_name}: {len(missing)} requested ecg_id(s) are completely absent from this "
            f"source (not just missing a value) - a join would silently invent NaN for them. "
            f"Example ids: {sorted(missing)[:10]}"
        )


def verify_bounded_coverage(source_name, required_ids, available_index, max_missing_frac=0.01):
    """Like verify_coverage, but allows the known, already-documented
    small gap in a third-party source (Uni-G) instead of treating every
    absence as a join bug. Still stops the run if the gap is far bigger
    than the known ~0.02% background rate (folds 1-8) would predict -
    that would mean something new and wrong, not the same known gap."""
    missing = set(required_ids) - set(available_index)
    frac = len(missing) / len(required_ids) if len(required_ids) else 0.0
    print(f"  {source_name}: {len(missing)}/{len(required_ids)} ({frac*100:.3f}%) ids "
          f"completely absent from source (reported as missing, not dropped - reindex "
          f"keeps every requested row regardless).")
    if frac > max_missing_frac:
        raise SourceIntegrityError(
            f"{source_name}: {len(missing)}/{len(required_ids)} ({frac*100:.3f}%) ids completely "
            f"absent - far above the known ~0.02% background rate from folds 1-8. "
            f"Example ids: {sorted(missing)[:10]}"
        )
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
FREEZE_DIR = Path("results/freeze")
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


def threshold_for_target_sensitivity(y, prob, target_sens):
    """Highest-specificity threshold whose sensitivity is closest to
    target_sens (ties broken toward the higher threshold, i.e. the one
    with fewer false alarms) - used only for the equal-sensitivity
    secondary analysis (professor's second review, item 2), never for
    G's own main cut-off."""
    grid = np.linspace(0.0, 1.0, 1001)
    best_thr, best_diff = 0.5, float("inf")
    for t in grid:
        pred = (prob >= t).astype(int)
        tp = np.sum((pred == 1) & (y == 1)); fn = np.sum((pred == 0) & (y == 1))
        sens = tp / (tp + fn) if (tp + fn) else 0.0
        diff = abs(sens - target_sens)
        if diff < best_diff or (diff == best_diff and t > best_thr):
            best_diff, best_thr = diff, t
    return float(best_thr)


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


def tree_evidence_apply(tree, leaf_table, X_raw, missing_any):
    leaf_id = tree.apply(X_raw)
    ev = np.array([leaf_table.get(int(l), 0.0) for l in leaf_id])
    ev[missing_any] = 0.0
    return ev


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


def load_fit_frame(label, folds):
    """Loads one classifier's neural scores + Uni-G + wave model for
    exactly the given folds. Used identically by freeze and score - the
    only difference is which folds are passed in. Wave-model measurements
    are ECG-derived, not classifier-derived, so they are loaded for both
    labels (fixed 2026-12-27: an earlier version loaded them for Ribeiro
    only, leaving the ResNet with no G_lite_wave artifact even though
    final_test_plan.md reports ResNet+G-lite(wave) on folds 1-8)."""
    folds9or10 = (9 in folds) or (10 in folds)
    if folds9or10:
        neural_csv = RIBEIRO_CSV_910 if label == "ribeiro" else RESNET_CSV_910
    else:
        neural_csv = RIBEIRO_CSV if label == "ribeiro" else RESNET_CSV
    preds = pd.read_csv(neural_csv, index_col="ecg_id")
    sub = filter_folds(preds, folds, allow_fold9=(9 in folds), allow_fold10=(10 in folds))
    verify_source_integrity(f"{label}_neural_predictions", sub, folds)

    meta_full = load_metadata(PTBXL_DIR)
    verify_coverage("ptbxl_metadata (label IDs)", sub.index, meta_full.index)
    meta = meta_full.loc[sub.index]

    unig_full = load_source(PTBXLPLUS_DIR, "unig")
    verify_bounded_coverage("unig_features", sub.index, unig_full.index)
    all_cols = sorted(set(G_COLS) | set(sum(ONTOLOGY_FEATURES.values(), [])))
    cols = {}
    for col in all_cols:
        vals = unig_full[col].reindex(sub.index).to_numpy() if col in unig_full.columns else np.full(len(sub), np.nan)
        cols[col] = vals
        cols[f"{col}_missing"] = np.isnan(vals).astype(int)
    unig = pd.DataFrame(cols, index=sub.index)

    wave_raw = pd.read_csv(WAVE_CSV_910 if folds9or10 else WAVE_CSV, index_col="ecg_id")
    if folds9or10:
        # Only the _910 file carries its own strat_fold column (the
        # folds-1-8 wave CSV predates that and is never used for a 9/10
        # request anyway) - the exact-count check applies here too.
        verify_source_integrity("wave_model_predictions", wave_raw, folds)
    elif not wave_raw.index.is_unique:
        dupes = wave_raw.index[wave_raw.index.duplicated()].unique().tolist()
        raise SourceIntegrityError(f"wave_model_predictions: duplicate ecg_id in loaded rows: {dupes[:10]}")
    verify_coverage("wave_model_predictions", sub.index, wave_raw.index)
    wave = wave_raw.reindex(sub.index)
    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)
    wave_vals = {"PR_Int_Global": wave["pr_ms"].to_numpy(), "QRS_Dur_Global": wave["qrs_ms"].to_numpy(), "HR__Global": hr_wave}
    wave_df = pd.DataFrame(index=sub.index)
    for col in GLITE_COLS:
        wave_df[col] = wave_vals[col]
        wave_df[f"{col}_missing"] = np.isnan(wave_vals[col]).astype(int)

    return sub, meta, unig, wave_df


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


def package_versions():
    import sklearn
    return {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__}


def input_checksums():
    """Checksums of everything the freeze itself does not produce but the
    score step's numbers still depend on: weights, preprocessing code,
    measurement-extraction inputs and code, and the evaluation script
    itself - item 6 of Parth's professor's review ("confirm weights,
    preprocessing, cut-offs, measurement extraction, hyperparameters and
    evaluation code are all covered by the freeze and its checksums").
    Cut-offs and hyperparameters are already covered per-system, in the
    artifacts and H_best_params below - this covers the rest.

    Extended per Parth's second close-the-gaps review (2026-12-27): the
    wave-delineation model's own weights (previously only its pipeline
    *code* was checksummed, not the trained weights it loads), the
    ResNet's preprocessing script (scripts/22_build_signal_cache.py -
    scripts/33's load_signals() is explicitly built to match it; the
    mean/std normalization itself lives inside resnet_final_pt, already
    checksummed), and the three folds-9/10 prediction scripts
    (scripts/32/33/34) that Part B of that review will actually run."""
    paths = {
        "ribeiro_model_hdf5": "data/raw/ribeiro_model_extracted/model/model.hdf5",
        "resnet_final_pt": "checkpoints/resnet/final.pt",
        "wave_model_weights_pt": r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt",
        "ribeiro_predictions_csv": RIBEIRO_CSV,
        "resnet_oof_predictions_csv": RESNET_CSV,
        "wave_model_predictions_csv": WAVE_CSV,
        "unig_features_csv": f"{PTBXLPLUS_DIR}/features/unig_features.csv",
        "evaluation_script": __file__,
        "ribeiro_preprocessing_script": "src/neural/ribeiro_convert.py",
        "resnet_preprocessing_script": "scripts/22_build_signal_cache.py",
        "resnet_architecture_script": "src/neural/resnet1d.py",
        "folds910_predict_ribeiro_script": "scripts/32_predict_ribeiro_folds.py",
        "folds910_predict_resnet_script": "scripts/33_predict_resnet_folds.py",
        "folds910_predict_wave_model_script": "scripts/34_predict_wave_model_folds.py",
        "wave_model_pipeline_script": r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src\ecgenius\measure\pipeline.py",
    }
    out = {}
    for name, path in paths.items():
        try:
            out[name] = {"path": str(path), "sha256": sha256_file(path)}
        except FileNotFoundError:
            out[name] = {"path": str(path), "sha256": None, "note": "file not found at freeze time"}
    return out


def cmd_freeze(args):
    fit_folds = tuple(sorted(int(x) for x in args.fit_folds.split(",")))
    out_dir = FREEZE_DIR / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "tag": args.tag, "fit_folds": list(fit_folds), "created_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(), "package_versions": package_versions(),
        "input_checksums": input_checksums(),
        "G_exact_inputs": ["logit(neural_prob)"] + sum([[c, f"{c}_missing"] for c in G_COLS], []),
        "glite_exact_inputs": ["logit(neural_prob)"] + sum([[c, f"{c}_missing"] for c in GLITE_COLS], []),
        "H_hyperparameter_note": (
            "Fit fresh via one nested GridSearchCV inside the fit folds, at freeze time - "
            "NOT the 'modal of the 8 original per-fold runs' rule in final_test_plan.md's "
            "original Freezing procedure table, because those runs' best_params_ were never "
            "saved to disk. This supersedes that rule; the actual params used are below."
        ),
        "H_best_params": {}, "files": {},
        "G_equal_sensitivity_note": (
            "Secondary analysis only (professor's second review, item 2). A second "
            "threshold for G, 'equal_sens_threshold' in each G artifact, chosen inside "
            "the fit folds (nested GroupKFold OOF, same scheme as the main "
            "best-F1 threshold) to match A0's own fit-fold sensitivity at A0's main "
            "threshold. Scored separately at --mode score as 'G_equal_sensitivity'; "
            "does not touch G's own main threshold, the main test, or any pooled stat."
        ),
    }

    for label in ["ribeiro", "resnet"]:
        print(f"[freeze:{label}] fit_folds={fit_folds}", flush=True)
        _, meta, unig, wave_df = load_fit_frame(label, fit_folds)
        preds = pd.read_csv(RIBEIRO_CSV if label == "ribeiro" else RESNET_CSV, index_col="ecg_id")
        preds = filter_folds(preds, fit_folds)
        g_fit_folds = preds["strat_fold"].to_numpy()
        neural_cols = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}
        manifest["H_best_params"][label] = {}

        for model_cls, scp_code, name in DIAGNOSES:
            y = positive_label(meta, scp_code).to_numpy().astype(int)
            np_score = preds[neural_cols[model_cls]].to_numpy()
            artifact = {}

            inner_cv = GroupKFold(n_splits=len(np.unique(g_fit_folds)))

            def frozen_lr(X, return_oof=False):
                oof = cross_val_predict(lr_pipeline_factory(), X, y, cv=inner_cv, groups=g_fit_folds,
                                         method="predict_proba", n_jobs=1)[:, 1]
                thr = best_f1_threshold(y, oof)
                pipe = lr_pipeline_factory(); pipe.fit(X, y)
                return (pipe, float(thr), oof) if return_oof else (pipe, float(thr))

            # A0
            X_a0 = np_score.reshape(-1, 1)
            pipe, thr, a0_oof = frozen_lr(X_a0, return_oof=True)
            artifact["A0"] = {"pipeline": pipe, "threshold": thr}
            a0_fit_sensitivity = confusion_counts(y, (a0_oof >= thr).astype(int))["sensitivity"]

            # C: tree evidence + LR
            X_raw_tree = np.nan_to_num(unig[G_COLS].to_numpy(), nan=0.0)
            miss_any = (unig[[f"{c}_missing" for c in G_COLS]].to_numpy().sum(axis=1) > 0)
            tree = DecisionTreeClassifier(max_depth=TREE_DEPTH[name], min_samples_leaf=MIN_LEAF, random_state=42)
            ok = ~miss_any
            tree.fit(X_raw_tree[ok], y[ok])
            leaf_table = leaf_evidence_table(tree, X_raw_tree, y, miss_any)
            ev = tree_evidence_apply(tree, leaf_table, X_raw_tree, miss_any)
            p_clip = np.clip(np_score, 1e-6, 1 - 1e-6)
            X_c = np.column_stack([np.log(p_clip / (1 - p_clip)), ev])
            pipe, thr = frozen_lr(X_c)
            artifact["C"] = {"tree": tree, "leaf_table": leaf_table, "pipeline": pipe, "threshold": thr}

            # E: ontology reference + LR
            ref = build_reference_values(unig, y, ONTOLOGY_FEATURES[name])
            X_e = build_E_matrix(unig, np_score, ONTOLOGY_FEATURES[name], ref)
            pipe, thr = frozen_lr(X_e)
            artifact["E"] = {"reference": ref, "pipeline": pipe, "threshold": thr}

            # G
            X_g = build_matrix(unig, np_score, G_COLS)
            pipe, thr, g_oof = frozen_lr(X_g, return_oof=True)
            artifact["G"] = {"pipeline": pipe, "threshold": thr}
            # Secondary, equal-sensitivity analysis (professor's second review,
            # item 2): a second cut-off for G, chosen inside the fit folds so
            # that G's sensitivity matches A0's - never used for the main test.
            eq_thr = threshold_for_target_sensitivity(y, g_oof, a0_fit_sensitivity)
            artifact["G"]["equal_sens_threshold"] = eq_thr
            artifact["G"]["equal_sens_target_sensitivity"] = float(a0_fit_sensitivity)

            # H: one grid search here, at freeze time
            search = GridSearchCV(HistGradientBoostingClassifier(random_state=42), GBM_PARAM_GRID,
                                   cv=inner_cv, scoring="average_precision", n_jobs=2, refit=True)
            search.fit(X_g, y, groups=g_fit_folds)
            tuned_oof = cross_val_predict(HistGradientBoostingClassifier(random_state=42, **search.best_params_),
                                           X_g, y, cv=inner_cv, groups=g_fit_folds, method="predict_proba", n_jobs=1)[:, 1]
            h_thr = best_f1_threshold(y, tuned_oof)
            artifact["H"] = {"model": search.best_estimator_, "threshold": float(h_thr), "best_params": search.best_params_}
            manifest["H_best_params"][label][name] = search.best_params_

            # G-lite(wave model), both classifiers
            X_gl = build_matrix(wave_df, np_score, GLITE_COLS)
            pipe, thr = frozen_lr(X_gl)
            artifact["G_lite_wave"] = {"pipeline": pipe, "threshold": thr}

            path = out_dir / f"{label}_{name}.joblib"
            joblib.dump(artifact, path)
            manifest["files"][path.name] = sha256_file(path)
            print(f"  {name}: saved {path.name} ({manifest['files'][path.name][:12]}...)", flush=True)

    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str))
    print(f"\nFroze '{args.tag}' on folds {fit_folds} -> {out_dir}/")
    print("Nothing scored. No test fold read. Commit + tag before running --mode score for real.")


def bootstrap_net_auprc(y, a0_pred, a0_prob, pred, prob, boot_index_sets):
    """Also computes the diagnosis-wise harm-flag stats added per the
    professor's review (item 1): a paired bootstrap CI for the CHANGE from
    A0 in sensitivity/specificity/precision/F1, plus a "possible harm"
    flag when sensitivity, F1 or net gets worse for this diagnosis, even
    if the pooled result (computed by the caller) improves."""
    fm, ffa, bm, bfa = fixed_broken(a0_pred, pred, y)
    net_point = (fm + ffa) - (bm + bfa)
    cm, a0_cm = confusion_counts(y, pred), confusion_counts(y, a0_pred)
    net_boot, auprc_diff_boot = [], []
    sens_diff_boot, spec_diff_boot, prec_diff_boot, f1_diff_boot = [], [], [], []
    for idx in boot_index_sets:
        yy, prd, a0p = y[idx], pred[idx], a0_pred[idx]
        fmb, ffab, bmb, bfab = fixed_broken(a0p, prd, yy)
        net_boot.append((fmb + ffab) - (bmb + bfab))
        if 0 < yy.sum() < len(yy):
            auprc_diff_boot.append(average_precision_score(yy, prob[idx]) - average_precision_score(yy, a0_prob[idx]))
        else:
            auprc_diff_boot.append(np.nan)
        cmb, a0cmb = confusion_counts(yy, prd), confusion_counts(yy, a0p)
        sens_diff_boot.append(cmb["sensitivity"] - a0cmb["sensitivity"])
        spec_diff_boot.append(cmb["specificity"] - a0cmb["specificity"])
        prec_diff_boot.append(cmb["precision"] - a0cmb["precision"])
        f1_diff_boot.append(cmb["F1"] - a0cmb["F1"])
    net_boot = np.array(net_boot); auprc_diff_boot = np.array(auprc_diff_boot)

    def ci95(v):
        return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    sensitivity_change = cm["sensitivity"] - a0_cm["sensitivity"]
    f1_change = cm["F1"] - a0_cm["F1"]
    harm_reasons = []
    if sensitivity_change < 0:
        harm_reasons.append(f"sensitivity down {sensitivity_change:+.3f} vs A0")
    if f1_change < 0:
        harm_reasons.append(f"F1 down {f1_change:+.3f} vs A0")
    if net_point < 0:
        harm_reasons.append(f"net negative ({net_point})")

    stats = {
        "fixed_total": fm + ffa, "broken_total": bm + bfa, "net_point": int(net_point),
        "net_95ci": ci95(net_boot),
        "auprc_diff_point": float(average_precision_score(y, prob) - average_precision_score(y, a0_prob)),
        "auprc_diff_95ci": ci95(auprc_diff_boot),
        "sensitivity_change_vs_A0": sensitivity_change, "sensitivity_change_95ci": ci95(sens_diff_boot),
        "specificity_change_vs_A0": cm["specificity"] - a0_cm["specificity"], "specificity_change_95ci": ci95(spec_diff_boot),
        "precision_change_vs_A0": cm["precision"] - a0_cm["precision"], "precision_change_95ci": ci95(prec_diff_boot),
        "F1_change_vs_A0": f1_change, "F1_change_95ci": ci95(f1_diff_boot),
        "possible_harm": len(harm_reasons) > 0, "harm_reasons": harm_reasons,
    }
    return stats, net_boot, auprc_diff_boot


def select_examples(seed, a0_pred, pred, y, n=10):
    """10 fixed and 10 broken example records, chosen by a fixed seed - not
    picked by hand (item 7 of Parth's 2026-12-27 fix list)."""
    rng = np.random.RandomState(seed)
    fixed_pool = np.where(((a0_pred == 0) & (y == 1) & (pred == 1)) | ((a0_pred == 1) & (y == 0) & (pred == 0)))[0]
    broken_pool = np.where(((a0_pred == 1) & (y == 1) & (pred == 0)) | ((a0_pred == 0) & (y == 0) & (pred == 1)))[0]
    fixed_sel = rng.choice(fixed_pool, size=min(n, len(fixed_pool)), replace=False) if len(fixed_pool) else fixed_pool
    broken_sel = rng.choice(broken_pool, size=min(n, len(broken_pool)), replace=False) if len(broken_pool) else broken_pool
    return fixed_sel, broken_sel


def apply_artifact(sysname, art, unig_test, wave_test, np_score):
    if sysname == "A0":
        X = np_score.reshape(-1, 1)
    elif sysname == "C":
        X_raw = np.nan_to_num(unig_test[G_COLS].to_numpy(), nan=0.0)
        miss_any = (unig_test[[f"{c}_missing" for c in G_COLS]].to_numpy().sum(axis=1) > 0)
        ev = tree_evidence_apply(art["tree"], art["leaf_table"], X_raw, miss_any)
        p_clip = np.clip(np_score, 1e-6, 1 - 1e-6)
        X = np.column_stack([np.log(p_clip / (1 - p_clip)), ev])
    elif sysname == "E":
        X = build_E_matrix(unig_test, np_score, list(art["reference"].keys()), art["reference"])
    elif sysname == "G":
        X = build_matrix(unig_test, np_score, G_COLS)
    elif sysname == "H":
        X = build_matrix(unig_test, np_score, G_COLS)
    elif sysname == "G_lite_wave":
        X = build_matrix(wave_test, np_score, GLITE_COLS)
    else:
        raise ValueError(sysname)
    model = art["model"] if sysname == "H" else art["pipeline"]
    prob = model.predict_proba(X)[:, 1]
    pred = (prob >= art["threshold"]).astype(int)
    return prob, pred


def cmd_score(args):
    test_folds = tuple(sorted(int(x) for x in args.test_folds.split(",")))
    in_dir = FREEZE_DIR / args.tag
    manifest = json.loads((in_dir / "manifest.json").read_text())
    print(f"Loaded freeze '{args.tag}' (fit_folds={manifest['fit_folds']}, "
          f"git_commit={manifest['git_commit']}, created {manifest['created_at']})")

    for fname, expected in manifest["files"].items():
        actual = sha256_file(in_dir / fname)
        if actual != expected:
            print(f"CHECKSUM MISMATCH on {fname}: expected {expected}, got {actual}. Refusing to score.", file=sys.stderr)
            sys.exit(1)
    print(f"All {len(manifest['files'])} frozen files verified against their checksums.")

    fold_overlap = set(manifest["fit_folds"]) & set(test_folds)
    if fold_overlap:
        print(f"REFUSING: fit folds and test folds overlap: {fold_overlap}", file=sys.stderr)
        sys.exit(1)

    checks = []
    examples = []
    label_ecg_id_sets = {}
    report = {"tag": args.tag, "fit_folds": manifest["fit_folds"], "test_folds": list(test_folds)}
    for label in ["ribeiro", "resnet"]:
        print(f"[score:{label}] test_folds={test_folds}", flush=True)
        sub, meta, unig_test, wave_test = load_fit_frame(label, test_folds)
        _, fit_meta, _, _ = load_fit_frame(label, tuple(manifest["fit_folds"]))
        neural_cols = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}
        label_ecg_id_sets[label] = set(sub.index)
        if len(label_ecg_id_sets) > 1:
            sets = list(label_ecg_id_sets.values())
            mismatch = sets[0].symmetric_difference(sets[-1])
            if mismatch:
                print(f"REFUSING: ribeiro and resnet cover different ecg_id sets "
                      f"({len(mismatch)} ids differ). Refusing to score.", file=sys.stderr)
                sys.exit(1)

        patient_overlap = int(len(set(fit_meta["patient_id"]) & set(meta["patient_id"])))
        if patient_overlap:
            print(f"REFUSING: {patient_overlap} patients appear in both the frozen fit folds "
                  f"and the test folds. Refusing to score.", file=sys.stderr)
            sys.exit(1)
        checks.append({"classifier": label, "n_fit": len(fit_meta), "n_test": len(sub), "test_folds": list(test_folds),
                        "fit_patients": int(fit_meta["patient_id"].nunique()),
                        "test_patients": int(meta["patient_id"].nunique()),
                        "patient_overlap_fit_test": patient_overlap,
                        "unig_missing_counts_test": {c: int(unig_test[f"{c}_missing"].sum()) for c in G_COLS}})

        patient_to_idx, unique_patients = build_patient_index(meta["patient_id"].to_numpy())
        rng_master = np.random.RandomState(42)
        boot_index_sets = []
        for _ in range(N_BOOTSTRAP):
            sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
            boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

        out = {"per_diagnosis": {}, "thresholds": {}}
        systems_present = ["C", "E", "G", "H", "G_lite_wave"]
        pooled_net_boot = {s: np.zeros(N_BOOTSTRAP) for s in systems_present}
        pooled_auprc_diff_boot = {s: [] for s in systems_present}
        pooled_fixed = {s: 0 for s in systems_present}
        pooled_broken = {s: 0 for s in systems_present}

        for model_cls, scp_code, name in DIAGNOSES:
            art = joblib.load(in_dir / f"{label}_{name}.joblib")
            y = positive_label(meta, scp_code).to_numpy().astype(int)
            np_score = sub[neural_cols[model_cls]].to_numpy()
            checks.append({"classifier": label, "diagnosis": name, "n_pos_test": int(y.sum()), "n_test": len(y)})

            out["thresholds"][name] = {s: art[s]["threshold"] for s in ["A0"] + systems_present}

            a0_prob, a0_pred = apply_artifact("A0", art["A0"], unig_test, wave_test, np_score)
            a0_cm = confusion_counts(y, a0_pred)
            diag_out = {"A0": {**a0_cm, "AUPRC": float(average_precision_score(y, a0_prob))}}
            for sysname in systems_present:
                prob, pred = apply_artifact(sysname, art[sysname], unig_test, wave_test, np_score)
                stats, net_boot, auprc_diff_boot = bootstrap_net_auprc(y, a0_pred, a0_prob, pred, prob, boot_index_sets)
                cm = confusion_counts(y, pred)
                diag_out[sysname] = {**cm, "AUPRC": float(average_precision_score(y, prob)), **stats}
                pooled_net_boot[sysname] += net_boot
                pooled_auprc_diff_boot[sysname].append(auprc_diff_boot)
                pooled_fixed[sysname] += stats["fixed_total"]
                pooled_broken[sysname] += stats["broken_total"]
                flag = " [POSSIBLE HARM: " + "; ".join(stats["harm_reasons"]) + "]" if stats["possible_harm"] else ""
                print(f"  {name} {sysname}: F1={cm['F1']:.4f} spec={cm['specificity']:.4f} "
                      f"NET={stats['net_point']} {stats['net_95ci']}{flag}", flush=True)
                if sysname == "G":
                    # Secondary, equal-sensitivity analysis (professor's second
                    # review, item 2): same G probabilities, a different cut-off
                    # chosen at freeze time to match A0's sensitivity. Reported
                    # alongside, never fed into pooled stats or possible_harm.
                    eq_thr = art["G"]["equal_sens_threshold"]
                    eq_pred = (prob >= eq_thr).astype(int)
                    eq_cm = confusion_counts(y, eq_pred)
                    eq_spec_boot, eq_prec_boot, eq_fp_boot = [], [], []
                    for idx in boot_index_sets:
                        eq_cm_b = confusion_counts(y[idx], eq_pred[idx])
                        eq_spec_boot.append(eq_cm_b["specificity"]); eq_prec_boot.append(eq_cm_b["precision"])
                        eq_fp_boot.append(eq_cm_b["FP"])
                    diag_out["G_equal_sensitivity"] = {
                        **eq_cm, "threshold": eq_thr,
                        "target_sensitivity_from_fit_folds": art["G"]["equal_sens_target_sensitivity"],
                        "A0_sensitivity_on_test": a0_cm["sensitivity"],
                        "false_alarms_removed_vs_A0": a0_cm["FP"] - eq_cm["FP"],
                        "real_cases_lost_vs_A0": eq_cm["FN"] - a0_cm["FN"],
                        "specificity_95ci": [float(np.percentile(eq_spec_boot, 2.5)), float(np.percentile(eq_spec_boot, 97.5))],
                        "precision_95ci": [float(np.percentile(eq_prec_boot, 2.5)), float(np.percentile(eq_prec_boot, 97.5))],
                        "FP_95ci": [float(np.percentile(eq_fp_boot, 2.5)), float(np.percentile(eq_fp_boot, 97.5))],
                    }
                    fixed_idx, broken_idx = select_examples(42, a0_pred, pred, y)
                    for idx, kind in [(i, "fixed") for i in fixed_idx] + [(i, "broken") for i in broken_idx]:
                        examples.append({
                            "classifier": label, "diagnosis": name, "kind": kind,
                            "ecg_id": int(sub.index[idx]),
                            "measurements": {c: (None if pd.isna(unig_test[c].iloc[idx]) else float(unig_test[c].iloc[idx])) for c in G_COLS},
                            "neural_score": float(np_score[idx]), "true_label": int(y[idx]),
                            "A0_prob": float(a0_prob[idx]), "A0_pred": int(a0_pred[idx]),
                            "G_prob": float(prob[idx]), "G_pred": int(pred[idx]),
                        })
            out["per_diagnosis"][name] = diag_out

        pooled = {}
        diag_names = [d[2] for d in DIAGNOSES]
        for sysname in systems_present:
            pooled_net = pooled_net_boot[sysname]
            macro_auprc_diff_boot = np.nanmean(np.array(pooled_auprc_diff_boot[sysname]), axis=0)
            pooled[sysname] = {
                "fixed_total": pooled_fixed[sysname], "broken_total": pooled_broken[sysname],
                "net_point": pooled_fixed[sysname] - pooled_broken[sysname],
                "net_95ci": [float(np.percentile(pooled_net, 2.5)), float(np.percentile(pooled_net, 97.5))],
                "auprc_diff_point": float(np.nanmean(macro_auprc_diff_boot)),
                "auprc_diff_95ci": [float(np.nanpercentile(macro_auprc_diff_boot, 2.5)),
                                    float(np.nanpercentile(macro_auprc_diff_boot, 97.5))],
                "F1_macro": float(np.mean([out["per_diagnosis"][d][sysname]["F1"] for d in diag_names])),
                "sensitivity_macro": float(np.mean([out["per_diagnosis"][d][sysname]["sensitivity"] for d in diag_names])),
                "specificity_macro": float(np.mean([out["per_diagnosis"][d][sysname]["specificity"] for d in diag_names])),
                "any_diagnosis_possible_harm": any(out["per_diagnosis"][d][sysname]["possible_harm"] for d in diag_names),
            }
        pooled["A0"] = {
            "F1_macro": float(np.mean([out["per_diagnosis"][d]["A0"]["F1"] for d in diag_names])),
            "sensitivity_macro": float(np.mean([out["per_diagnosis"][d]["A0"]["sensitivity"] for d in diag_names])),
            "specificity_macro": float(np.mean([out["per_diagnosis"][d]["A0"]["specificity"] for d in diag_names])),
        }
        out["pooled"] = pooled
        report[label] = out

    report["sanity_checks"] = checks
    report["examples_g_vs_a0"] = examples
    out_path = f"results/31_final_test_score_{args.tag}.json"
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="mode", required=True)

    pf = sub.add_parser("freeze")
    pf.add_argument("--tag", required=True)
    pf.add_argument("--fit-folds", required=True, help="comma-separated, e.g. 1,2,3,4,5,6")

    ps = sub.add_parser("score")
    ps.add_argument("--tag", required=True)
    ps.add_argument("--test-folds", required=True, help="comma-separated, e.g. 7,8")
    ps.add_argument("--allow-fold9", action="store_true")
    ps.add_argument("--allow-fold10", action="store_true")

    args = ap.parse_args()

    if args.mode == "freeze":
        fit_folds = [int(x) for x in args.fit_folds.split(",")]
        if 9 in fit_folds or 10 in fit_folds:
            print("Refusing: fit folds must be within 1-8 for the measurement-level freeze "
                  "(the ResNet's own training already used folds 1-8 only, separately).", file=sys.stderr)
            sys.exit(1)
        cmd_freeze(args)
    else:
        test_folds = [int(x) for x in args.test_folds.split(",")]
        if 9 in test_folds and not args.allow_fold9:
            print("Refusing: test folds include 9 but --allow-fold9 was not passed.", file=sys.stderr)
            sys.exit(1)
        if 10 in test_folds and not args.allow_fold10:
            print("Refusing: test folds include 10 but --allow-fold10 was not passed.", file=sys.stderr)
            sys.exit(1)
        cmd_score(args)


if __name__ == "__main__":
    main()

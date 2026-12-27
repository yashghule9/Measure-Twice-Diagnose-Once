"""Scores the frozen `frozen-v1.2` systems on the full Chapman-Shaoxing/
Ningbo set (professor's fourth review: "GO. Run Chapman once on the full
set, using the success rule already in the plan. Main: Ribeiro + G-lite.
Secondary: ResNet + G-lite... report every diagnosis with harm flags,
AUPRC and matched cut-offs, then stop."). Chapman has no Uni-G features,
so only A0 and G_lite_wave exist here - the other systems (C/E/G/H) need
Uni-G and are not applicable, per final_test_plan.md's Chapman section
("the wave model (WP5), unchanged... no refitting, no recalibration, no
new cut-offs on Chapman").

Reuses scripts/31_final_test.py's own functions (confusion_counts,
bootstrap_net_auprc, build_matrix, build_patient_index, best_f1_threshold,
threshold_for_target_sensitivity) via importlib, the same technique
scripts/43 used - no logic is duplicated, only re-applied to Chapman's
own data and record-level bootstrap (Chapman has no patient ID - see
final_test_plan.md's "Bootstrap without patient IDs").

One number this script computes that was never saved in the frozen
artifact: G_lite_wave's own matched-cut-off threshold ("equal
sensitivity" vs A0), the G_lite_wave equivalent of the `G` system's
already-existing `equal_sens_threshold` (scripts/31's cmd_freeze did not
pass return_oof=True for G_lite_wave, so it was never computed there).
This is recomputed here by re-running the IDENTICAL deterministic,
already-frozen fit procedure (same seed, same nested GroupKFold, same
fit folds 1-8, same code) - not a new choice, not new data, not a refit
of anything that reaches Chapman: it only finishes a calculation the
freeze step was already specified to make, using folds 1-8 alone, before
any Chapman record is read.
"""
import csv
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict

SPEC = importlib.util.spec_from_file_location("final_test_31", "scripts/31_final_test.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

TAG = "frozen-v1.2"
PRED_CSV = Path("results/46_chapman_predictions.csv")
OUT_JSON = Path("results/48_chapman_score.json")
N_BOOTSTRAP = m.N_BOOTSTRAP
SNOMED = {"1AVB": "270492004", "CRBBB": "59118001", "CLBBB": "164909002"}
NEURAL_COLS = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}


def ci95(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


def glite_equal_sens_threshold(label, model_cls, scp_code, fit_folds):
    """Re-derives, from folds 1-8 alone, the threshold at which
    G_lite_wave's own sensitivity matches A0's own fit-fold sensitivity -
    identical procedure to cmd_freeze's existing G.equal_sens_threshold,
    just applied to G_lite_wave, which cmd_freeze never ran this for."""
    _, meta, _, wave_df = m.load_fit_frame(label, fit_folds)
    preds = pd.read_csv(m.RIBEIRO_CSV if label == "ribeiro" else m.RESNET_CSV, index_col="ecg_id")
    preds = m.filter_folds(preds, fit_folds)
    g_fit_folds = preds["strat_fold"].to_numpy()
    inner_cv = GroupKFold(n_splits=len(np.unique(g_fit_folds)))
    y = m.positive_label(meta, scp_code).to_numpy().astype(int)
    np_score = preds[NEURAL_COLS[model_cls]].to_numpy()

    a0_oof = cross_val_predict(m.lr_pipeline_factory(), np_score.reshape(-1, 1), y, cv=inner_cv,
                                groups=g_fit_folds, method="predict_proba", n_jobs=1)[:, 1]
    a0_thr = m.best_f1_threshold(y, a0_oof)
    a0_fit_sensitivity = m.confusion_counts(y, (a0_oof >= a0_thr).astype(int))["sensitivity"]

    X_gl = m.build_matrix(wave_df, np_score, m.GLITE_COLS)
    g_lite_oof = cross_val_predict(m.lr_pipeline_factory(), X_gl, y, cv=inner_cv,
                                    groups=g_fit_folds, method="predict_proba", n_jobs=1)[:, 1]
    eq_thr = m.threshold_for_target_sensitivity(y, g_lite_oof, a0_fit_sensitivity)
    return float(eq_thr), float(a0_fit_sensitivity)


def load_chapman_frame():
    with open(PRED_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    df = pd.DataFrame(rows).set_index("record_id")
    for c in ["pr_ms", "qrs_ms", "rr_ms", "qtc_bazett_ms", "n_beats",
              "ribeiro_1dAVb", "ribeiro_RBBB", "ribeiro_LBBB",
              "resnet_1dAVb", "resnet_RBBB", "resnet_LBBB"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    hr = np.where(df["rr_ms"].to_numpy() > 0, 60000.0 / df["rr_ms"].to_numpy(), np.nan)
    wave_vals = {"PR_Int_Global": df["pr_ms"].to_numpy(), "QRS_Dur_Global": df["qrs_ms"].to_numpy(), "HR__Global": hr}
    wave_df = pd.DataFrame(index=df.index)
    for col in m.GLITE_COLS:
        wave_df[col] = wave_vals[col]
        wave_df[f"{col}_missing"] = np.isnan(wave_vals[col]).astype(int)
    return df, wave_df


def main():
    in_dir = m.FREEZE_DIR / TAG
    manifest = json.loads((in_dir / "manifest.json").read_text())
    for fname, expected in manifest["files"].items():
        actual = m.sha256_file(in_dir / fname)
        if actual != expected:
            raise SystemExit(f"CHECKSUM MISMATCH on {fname}. Refusing to score.")
    print(f"'{TAG}' checksums verified ({len(manifest['files'])} files). fit_folds={manifest['fit_folds']}")
    fit_folds = tuple(manifest["fit_folds"])

    df, wave_df = load_chapman_frame()
    n_total = len(df)
    print(f"Chapman records to score: {n_total}")

    rng_master = np.random.RandomState(42)
    boot_index_sets = [rng_master.choice(n_total, size=n_total, replace=True) for _ in range(N_BOOTSTRAP)]

    report = {"tag": TAG, "fit_folds": list(fit_folds), "n_chapman_included": n_total, "classifiers": {}}
    for label in ["ribeiro", "resnet"]:
        print(f"\n=== {label} ===")
        pooled_net_boot = np.zeros(N_BOOTSTRAP)
        pooled_auprc_diff_boot = []
        pooled_f1_diff_boot = []
        eq_fp_boot_total = np.zeros(N_BOOTSTRAP)
        eq_fn_boot_total = np.zeros(N_BOOTSTRAP)
        eq_fixed_total_point = 0
        eq_broken_total_point = 0
        eq_spec_boot_per_diag = []
        eq_prec_boot_per_diag = []
        out = {"per_diagnosis": {}}

        for model_cls, scp_code, name in m.DIAGNOSES:
            art = joblib.load(in_dir / f"{label}_{name}.joblib")
            y = np.array([1 if SNOMED[name] in str(row).split(",") else 0 for row in df["dx_codes"]], dtype=int)
            np_score = df[f"{label}_{model_cls}"].to_numpy()

            a0_prob, a0_pred = m.apply_artifact("A0", art["A0"], None, wave_df, np_score)
            a0_cm = m.confusion_counts(y, a0_pred)
            diag_out = {"n_pos": int(y.sum()), "A0": {**a0_cm, "AUPRC": float(m.average_precision_score(y, a0_prob))}}

            prob, pred = m.apply_artifact("G_lite_wave", art["G_lite_wave"], None, wave_df, np_score)
            stats, net_boot, auprc_diff_boot = m.bootstrap_net_auprc(y, a0_pred, a0_prob, pred, prob, boot_index_sets)
            cm = m.confusion_counts(y, pred)
            diag_out["G_lite_wave"] = {**cm, "AUPRC": float(m.average_precision_score(y, prob)), **stats}
            pooled_net_boot += net_boot
            pooled_auprc_diff_boot.append(auprc_diff_boot)
            f1_diff_boot = []
            for idx in boot_index_sets:
                f1_diff_boot.append(m.confusion_counts(y[idx], pred[idx])["F1"] - m.confusion_counts(y[idx], a0_pred[idx])["F1"])
            pooled_f1_diff_boot.append(np.array(f1_diff_boot))

            flag = " [POSSIBLE HARM: " + "; ".join(stats["harm_reasons"]) + "]" if stats["possible_harm"] else ""
            print(f"  {name}: n_pos={int(y.sum())}/{n_total}  A0 F1={a0_cm['F1']:.4f}  "
                  f"G-lite F1={cm['F1']:.4f}  NET={stats['net_point']} {stats['net_95ci']}{flag}")

            eq_thr, target_sens = glite_equal_sens_threshold(label, model_cls, scp_code, fit_folds)
            eq_pred = (prob >= eq_thr).astype(int)
            eq_cm = m.confusion_counts(y, eq_pred)
            eq_spec_boot = np.empty(N_BOOTSTRAP); eq_prec_boot = np.empty(N_BOOTSTRAP)
            for b, idx in enumerate(boot_index_sets):
                yy, eqp, a0p = y[idx], eq_pred[idx], a0_pred[idx]
                eq_cmb, a0cmb = m.confusion_counts(yy, eqp), m.confusion_counts(yy, a0p)
                eq_fp_boot_total[b] += a0cmb["FP"] - eq_cmb["FP"]
                eq_fn_boot_total[b] += eq_cmb["FN"] - a0cmb["FN"]
                eq_spec_boot[b] = eq_cmb["specificity"]; eq_prec_boot[b] = eq_cmb["precision"]
            eq_spec_boot_per_diag.append(eq_spec_boot); eq_prec_boot_per_diag.append(eq_prec_boot)
            eq_fixed_total_point += a0_cm["FP"] - eq_cm["FP"]
            eq_broken_total_point += eq_cm["FN"] - a0_cm["FN"]
            diag_out["G_lite_equal_sensitivity"] = {
                **eq_cm, "threshold": eq_thr, "target_sensitivity_from_fit_folds": target_sens,
                "A0_sensitivity_on_chapman": a0_cm["sensitivity"],
                "false_alarms_removed_vs_A0": a0_cm["FP"] - eq_cm["FP"],
                "real_cases_lost_vs_A0": eq_cm["FN"] - a0_cm["FN"],
                "specificity_95ci": ci95(eq_spec_boot), "precision_95ci": ci95(eq_prec_boot),
            }
            print(f"    matched cut-offs (dev-sensitivity {target_sens:.3f}): FA removed {diag_out['G_lite_equal_sensitivity']['false_alarms_removed_vs_A0']}, "
                  f"real cases lost {diag_out['G_lite_equal_sensitivity']['real_cases_lost_vs_A0']}")

            out["per_diagnosis"][name] = diag_out

        diag_names = [d[2] for d in m.DIAGNOSES]
        pooled_point = int(sum(out["per_diagnosis"][n]["G_lite_wave"]["net_point"] for n in diag_names))
        pooled_ci = ci95(pooled_net_boot)
        if pooled_ci[0] > 0:
            verdict = "SUCCESS"
        elif pooled_point > 0:
            verdict = "PARTIAL"
        else:
            verdict = "FAILURE"
        out["pooled"] = {
            "net_point": pooled_point, "net_95ci": pooled_ci, "verdict": verdict,
            "auprc_diff_95ci_per_diagnosis": [ci95(b) for b in pooled_auprc_diff_boot],
            "F1_macro_change_vs_A0_95ci": ci95(np.mean(np.stack(pooled_f1_diff_boot), axis=0)),
            "F1_macro_A0": float(np.mean([out["per_diagnosis"][n]["A0"]["F1"] for n in diag_names])),
            "F1_macro_G_lite_wave": float(np.mean([out["per_diagnosis"][n]["G_lite_wave"]["F1"] for n in diag_names])),
            "sensitivity_macro_A0": float(np.mean([out["per_diagnosis"][n]["A0"]["sensitivity"] for n in diag_names])),
            "sensitivity_macro_G_lite_wave": float(np.mean([out["per_diagnosis"][n]["G_lite_wave"]["sensitivity"] for n in diag_names])),
            "any_diagnosis_possible_harm": any(out["per_diagnosis"][n]["G_lite_wave"]["possible_harm"] for n in diag_names),
        }
        eq_spec_macro_boot = np.mean(np.stack(eq_spec_boot_per_diag), axis=0)
        eq_prec_macro_boot = np.mean(np.stack(eq_prec_boot_per_diag), axis=0)
        out["equal_sensitivity_pooled"] = {
            "false_alarms_removed_vs_A0_point": int(eq_fixed_total_point),
            "false_alarms_removed_vs_A0_95ci": ci95(eq_fp_boot_total),
            "real_cases_lost_vs_A0_point": int(eq_broken_total_point),
            "real_cases_lost_vs_A0_95ci": ci95(eq_fn_boot_total),
            "specificity_macro_point": float(np.mean(eq_spec_macro_boot)),
            "specificity_macro_95ci": ci95(eq_spec_macro_boot),
            "precision_macro_point": float(np.mean(eq_prec_macro_boot)),
            "precision_macro_95ci": ci95(eq_prec_macro_boot),
        }
        print(f"  POOLED NET = {pooled_point} {pooled_ci} -> {verdict}")
        report["classifiers"][label] = out

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

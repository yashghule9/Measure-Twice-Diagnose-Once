"""Reporting only - professor's 4th review, Part A, 2026-12-27.

Computes additional pooled statistics (G vs C/E/H net difference with
intervals, pooled macro-F1 change from A0 with intervals, pooled
equal-sensitivity totals with intervals) from the already-frozen
frozen-v1.2 artifacts and the already-committed real folds-9/10 data -
the same inputs results/31_final_test_score_frozen-v1.2.json came from.
No refit, no rescoring, no threshold change: this only recomputes
bootstrap arrays that cmd_score itself derives internally but does not
persist to its JSON, using the identical seed (42) and the identical
patient-bootstrap construction, so every number here is reproducible
from what is already on disk.
"""
import importlib.util
import json

import joblib
import numpy as np

SPEC = importlib.util.spec_from_file_location("final_test_31", "scripts/31_final_test.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

TAG = "frozen-v1.2"
TEST_FOLDS = (9, 10)
SYSTEMS = ["C", "E", "G", "H", "G_lite_wave"]
N_BOOTSTRAP = m.N_BOOTSTRAP
in_dir = m.FREEZE_DIR / TAG


def ci95(v):
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]


report = {}
for label in ["ribeiro", "resnet"]:
    sub, meta, unig_test, wave_test = m.load_fit_frame(label, TEST_FOLDS)
    neural_cols = {"1dAVb": "1dAVb", "RBBB": "RBBB", "LBBB": "LBBB"}

    patient_to_idx, unique_patients = m.build_patient_index(meta["patient_id"].to_numpy())
    rng_master = np.random.RandomState(42)
    boot_index_sets = []
    for _ in range(N_BOOTSTRAP):
        sample_patients = rng_master.choice(unique_patients, size=len(unique_patients), replace=True)
        boot_index_sets.append(np.concatenate([patient_to_idx[pid] for pid in sample_patients]))

    net_boot_by_sys = {s: np.zeros(N_BOOTSTRAP) for s in SYSTEMS}
    f1_diff_boot_per_diag_by_sys = {s: [] for s in SYSTEMS}  # list of 3 arrays, pooled by macro-mean
    eq_fp_boot_total = np.zeros(N_BOOTSTRAP)
    eq_fn_boot_total = np.zeros(N_BOOTSTRAP)
    eq_spec_boot_per_diag = []
    eq_prec_boot_per_diag = []
    eq_fixed_total_point = 0
    eq_broken_total_point = 0

    for model_cls, scp_code, name in m.DIAGNOSES:
        art = joblib.load(in_dir / f"{label}_{name}.joblib")
        y = m.positive_label(meta, scp_code).to_numpy().astype(int)
        np_score = sub[neural_cols[model_cls]].to_numpy()

        a0_prob, a0_pred = m.apply_artifact("A0", art["A0"], unig_test, wave_test, np_score)

        for sysname in SYSTEMS:
            prob, pred = m.apply_artifact(sysname, art[sysname], unig_test, wave_test, np_score)
            f1_diff_boot = np.empty(N_BOOTSTRAP)
            for b, idx in enumerate(boot_index_sets):
                yy, prd, a0p = y[idx], pred[idx], a0_pred[idx]
                fmb, ffab, bmb, bfab = m.fixed_broken(a0p, prd, yy)
                net_boot_by_sys[sysname][b] += (fmb + ffab) - (bmb + bfab)
                cmb, a0cmb = m.confusion_counts(yy, prd), m.confusion_counts(yy, a0p)
                f1_diff_boot[b] = cmb["F1"] - a0cmb["F1"]
            f1_diff_boot_per_diag_by_sys[sysname].append(f1_diff_boot)

        # Equal-sensitivity pooling (G only, "cut-offs matched on development data")
        a0_cm = m.confusion_counts(y, a0_pred)
        eq_thr = art["G"]["equal_sens_threshold"]
        g_prob, _ = m.apply_artifact("G", art["G"], unig_test, wave_test, np_score)
        eq_pred = (g_prob >= eq_thr).astype(int)
        eq_cm = m.confusion_counts(y, eq_pred)
        eq_fixed_total_point += a0_cm["FP"] - eq_cm["FP"]
        eq_broken_total_point += eq_cm["FN"] - a0_cm["FN"]
        eq_spec_boot = np.empty(N_BOOTSTRAP)
        eq_prec_boot = np.empty(N_BOOTSTRAP)
        for b, idx in enumerate(boot_index_sets):
            yy, eqp, a0p = y[idx], eq_pred[idx], a0_pred[idx]
            eq_cmb, a0cmb = m.confusion_counts(yy, eqp), m.confusion_counts(yy, a0p)
            eq_fp_boot_total[b] += a0cmb["FP"] - eq_cmb["FP"]
            eq_fn_boot_total[b] += eq_cmb["FN"] - a0cmb["FN"]
            eq_spec_boot[b] = eq_cmb["specificity"]
            eq_prec_boot[b] = eq_cmb["precision"]
        eq_spec_boot_per_diag.append(eq_spec_boot)
        eq_prec_boot_per_diag.append(eq_prec_boot)

    f1_macro_change_boot = {s: np.mean(np.stack(f1_diff_boot_per_diag_by_sys[s]), axis=0) for s in SYSTEMS}
    eq_spec_macro_boot = np.mean(np.stack(eq_spec_boot_per_diag), axis=0)
    eq_prec_macro_boot = np.mean(np.stack(eq_prec_boot_per_diag), axis=0)

    out = {
        "net_95ci_by_system": {s: ci95(net_boot_by_sys[s]) for s in SYSTEMS},
        "net_point_by_system_sanity_check": {s: float(np.mean(net_boot_by_sys[s])) for s in SYSTEMS},
        "F1_macro_change_vs_A0_95ci": {s: ci95(f1_macro_change_boot[s]) for s in SYSTEMS},
        "F1_macro_change_vs_A0_point": {s: float(np.mean(f1_macro_change_boot[s])) for s in SYSTEMS},
        "G_vs_other_methods_net_diff": {
            other: {
                "point": float(np.mean(net_boot_by_sys["G"]) - np.mean(net_boot_by_sys[other])),
                "95ci": ci95(net_boot_by_sys["G"] - net_boot_by_sys[other]),
            }
            for other in ["C", "E", "H"]
        },
        "equal_sensitivity_pooled": {
            "false_alarms_removed_vs_A0_point": int(eq_fixed_total_point),
            "false_alarms_removed_vs_A0_95ci": ci95(eq_fp_boot_total),
            "real_cases_lost_vs_A0_point": int(eq_broken_total_point),
            "real_cases_lost_vs_A0_95ci": ci95(eq_fn_boot_total),
            "specificity_macro_point": float(np.mean(eq_spec_macro_boot)),
            "specificity_macro_95ci": ci95(eq_spec_macro_boot),
            "precision_macro_point": float(np.mean(eq_prec_macro_boot)),
            "precision_macro_95ci": ci95(eq_prec_macro_boot),
        },
    }
    report[label] = out

with open("results/43_folds910_report_stats.json", "w") as f:
    json.dump(report, f, indent=2)
print("Wrote results/43_folds910_report_stats.json")
print(json.dumps(report, indent=2))

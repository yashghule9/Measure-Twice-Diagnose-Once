"""Measurement agreement, item 2 of the professor's review. Wave model vs
Uni-G and vs 12SL, for PR, QRS and heart rate: bias, 95% limits of
agreement (Bland-Altman), a Bland-Altman plot each, whether the
disagreement grows with the value (proportional-bias slope), and missing
rate overall and by diagnosis. Then two impact checks. The wave model is
NOT corrected or retrained anywhere here - report only, folds 1-8 only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, ".")
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.ptbxlplus_loader import load_source

np.random.seed(42)

PRED_CSV = "results/10_ribeiro_predictions_folds1to9.csv"
WAVE_CSV = "results/03_wave_model_predictions_folds1to8.csv"
PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"
PLOT_DIR = Path("results/37_bland_altman")
OUT_JSON = "results/37_measurement_agreement.json"
N_BOOTSTRAP = 1000

DIAGNOSES = [("1dAVb", "1AVB", "1AVB"), ("RBBB", "CRBBB", "CRBBB"), ("LBBB", "CLBBB", "CLBBB")]
DX_GROUPS = ["NORM", "1AVB", "CRBBB", "CLBBB", "AFIB", "SBRAD", "LNGQT"]
DX_SCP = {"NORM": "NORM", "1AVB": "1dAVb", "CRBBB": "RBBB", "CLBBB": "LBBB",
          "AFIB": "AFIB", "SBRAD": "SBRAD", "LNGQT": "LNGQT"}
QUANTITIES = ["PR", "QRS", "HR"]
UNIG_COL = {"PR": "PR_Int_Global", "QRS": "QRS_Dur_Global", "HR": "HR__Global"}


def bland_altman(wave_vals, other_vals, label, out_path):
    both = ~np.isnan(wave_vals) & ~np.isnan(other_vals)
    n = int(both.sum())
    if n < 2:
        return {"n": n, "bias": None, "loa_95": None, "proportional_slope": None, "proportional_p": None}
    w, o = wave_vals[both], other_vals[both]
    diff = w - o
    mean = (w + o) / 2.0
    bias = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    loa = [bias - 1.96 * sd, bias + 1.96 * sd]
    slope, intercept, r, p, se = sps.linregress(mean, diff)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(mean, diff, s=4, alpha=0.25, color="steelblue")
    ax.axhline(bias, color="black", lw=1.2, label=f"bias={bias:.2f}")
    ax.axhline(loa[0], color="red", lw=1, ls="--", label="95% LoA")
    ax.axhline(loa[1], color="red", lw=1, ls="--")
    xs = np.linspace(mean.min(), mean.max(), 50)
    ax.plot(xs, slope * xs + intercept, color="orange", lw=1, label=f"slope={slope:.3f} (p={p:.3g})")
    ax.set_xlabel(f"mean of wave & {label.split('_vs_')[1]}")
    ax.set_ylabel("wave - other")
    ax.set_title(f"Bland-Altman: {label} (n={n})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)

    return {
        "n": n, "bias": round(bias, 3), "sd": round(sd, 3), "loa_95": [round(loa[0], 3), round(loa[1], 3)],
        "proportional_slope": round(float(slope), 5), "proportional_p": float(p),
        "grows_with_value": bool(p < 0.05 and abs(slope) > 1e-6),
        "plot": str(out_path),
    }


def missing_rate(values, mask):
    sub = values[mask]
    if len(sub) == 0:
        return {"n": 0, "missing": 0, "rate": None}
    miss = int(np.isnan(sub).sum())
    return {"n": int(len(sub)), "missing": miss, "rate": round(miss / len(sub), 4)}


def build_patient_index(patient_ids):
    order = np.argsort(patient_ids, kind="stable")
    sorted_pids = patient_ids[order]
    unique_pids, start = np.unique(sorted_pids, return_index=True)
    groups = np.split(order, start[1:])
    return dict(zip(unique_pids, groups)), unique_pids


def lr_pipeline_factory():
    return Pipeline([("scale", StandardScaler()), ("lr", LogisticRegression(max_iter=2000, random_state=42))])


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


def build_matrix(df, neural_prob, cols):
    p_clip = np.clip(neural_prob, 1e-6, 1 - 1e-6)
    logit_p = np.log(p_clip / (1 - p_clip))
    parts = [logit_p.reshape(-1, 1)]
    for col in cols:
        vals = np.nan_to_num(df[col].to_numpy(), nan=0.0)
        missing = df[f"{col}_missing"].to_numpy().astype(float)
        parts.append(vals.reshape(-1, 1)); parts.append(missing.reshape(-1, 1))
    return np.hstack(parts)


def fixed_broken(a0_pred, pred, y):
    fixed_miss = int(np.sum((a0_pred == 0) & (y == 1) & (pred == 1)))
    fixed_fa = int(np.sum((a0_pred == 1) & (y == 0) & (pred == 0)))
    broken_miss = int(np.sum((a0_pred == 1) & (y == 1) & (pred == 0)))
    broken_fa = int(np.sum((a0_pred == 0) & (y == 0) & (pred == 1)))
    return fixed_miss, fixed_fa, broken_miss, broken_fa


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    preds = pd.read_csv(PRED_CSV, index_col="ecg_id")
    preds8 = preds[preds["strat_fold"].isin(TRAIN_FOLDS)]
    meta8 = load_metadata(PTBXL_DIR).loc[preds8.index]
    unig = load_source(PTBXLPLUS_DIR, "unig").reindex(preds8.index)
    sl12 = load_source(PTBXLPLUS_DIR, "12sl").reindex(preds8.index)
    wave = pd.read_csv(WAVE_CSV, index_col="ecg_id").reindex(preds8.index)
    hr_wave = np.where(wave["rr_ms"].to_numpy() > 0, 60000.0 / wave["rr_ms"].to_numpy(), np.nan)
    wave_vals = {"PR": wave["pr_ms"].to_numpy(), "QRS": wave["qrs_ms"].to_numpy(), "HR": hr_wave}
    unig_vals = {q: unig[UNIG_COL[q]].to_numpy() for q in QUANTITIES}
    sl12_vals = {q: sl12[UNIG_COL[q]].to_numpy() for q in QUANTITIES}

    report = {"overall": {}, "by_diagnosis": {}, "missing_rate": {}}

    # --- bias / LoA / proportional-bias / plots, overall ---
    for q in QUANTITIES:
        report["overall"][q] = {
            "wave_vs_unig": bland_altman(wave_vals[q], unig_vals[q], f"{q}_vs_unig", PLOT_DIR / f"{q}_wave_vs_unig.png"),
            "wave_vs_12sl": bland_altman(wave_vals[q], sl12_vals[q], f"{q}_vs_12sl", PLOT_DIR / f"{q}_wave_vs_12sl.png"),
        }

    # --- by diagnosis (7 groups, same as reports/03) ---
    for dx in DX_GROUPS:
        mask = positive_label(meta8, DX_SCP[dx], min_likelihood=0.0).to_numpy()
        report["by_diagnosis"][dx] = {"n_records": int(mask.sum())}
        for q in QUANTITIES:
            report["by_diagnosis"][dx][q] = {
                "wave_vs_unig": bland_altman(wave_vals[q][mask], unig_vals[q][mask], f"{dx}_{q}_vs_unig",
                                              PLOT_DIR / f"{dx}_{q}_wave_vs_unig.png"),
                "wave_vs_12sl": bland_altman(wave_vals[q][mask], sl12_vals[q][mask], f"{dx}_{q}_vs_12sl",
                                              PLOT_DIR / f"{dx}_{q}_wave_vs_12sl.png"),
            }

    # --- missing rate, overall and by diagnosis, each source ---
    all_mask = np.ones(len(preds8), dtype=bool)
    for q in QUANTITIES:
        report["missing_rate"][q] = {
            "wave_overall": missing_rate(wave_vals[q], all_mask),
            "unig_overall": missing_rate(unig_vals[q], all_mask),
            "12sl_overall": missing_rate(sl12_vals[q], all_mask),
            "by_diagnosis": {},
        }
        for dx in DX_GROUPS:
            mask = positive_label(meta8, DX_SCP[dx], min_likelihood=0.0).to_numpy()
            report["missing_rate"][q]["by_diagnosis"][dx] = {
                "wave": missing_rate(wave_vals[q], mask),
                "unig": missing_rate(unig_vals[q], mask),
                "12sl": missing_rate(sl12_vals[q], mask),
            }

    # --- Impact 1: normal-QRS records crossing 120ms only because of bias ---
    impact1 = {}
    for other_name, other_qrs in [("unig", unig_vals["QRS"]), ("12sl", sl12_vals["QRS"])]:
        both = ~np.isnan(wave_vals["QRS"]) & ~np.isnan(other_qrs)
        crosses = both & (other_qrs < 120) & (wave_vals["QRS"] >= 120)
        impact1[f"crosses_120_only_on_wave_vs_{other_name}"] = {
            "n_records_both_known": int(both.sum()),
            "n_crosses": int(crosses.sum()),
            "pct_of_known": round(100 * int(crosses.sum()) / int(both.sum()), 3) if both.sum() else None,
        }
    report["impact_1_normal_qrs_crossing_120ms"] = impact1

    # --- Impact 2: is G-lite(wave, same-tool)'s net gain lower where PR/QRS disagree most? ---
    # Refit A0 and G-lite(wave) here (same leave-one-fold-out method as scripts/25/36,
    # nothing changed) to get per-record predictions for the stratified-by-disagreement check.
    groups_cv = preds8["strat_fold"].to_numpy()
    patient_ids = meta8["patient_id"].to_numpy()
    GLITE_COLS = ["PR_Int_Global", "QRS_Dur_Global", "HR__Global"]
    wave_df = pd.DataFrame(index=preds8.index)
    for col, q in zip(GLITE_COLS, ["PR", "QRS", "HR"]):
        wave_df[col] = wave_vals[q]
        wave_df[f"{col}_missing"] = np.isnan(wave_vals[q]).astype(int)

    patient_to_idx, unique_patients = build_patient_index(patient_ids)
    rng_master = np.random.RandomState(42)
    boot_index_sets = [np.concatenate([patient_to_idx[pid] for pid in rng_master.choice(unique_patients, size=len(unique_patients), replace=True)])
                        for _ in range(N_BOOTSTRAP)]

    disagreement_abs_pr = np.abs(wave_vals["PR"] - unig_vals["PR"])
    disagreement_abs_qrs = np.abs(wave_vals["QRS"] - unig_vals["QRS"])

    impact2 = {}
    for model_cls, scp_code, name in DIAGNOSES:
        print(f"[impact 2] fitting A0 / G-lite(wave) for {name}...", flush=True)
        y = positive_label(meta8, scp_code).to_numpy().astype(int)
        neural_prob = preds8[model_cls].to_numpy()
        a0_prob, a0_pred = fit_lr_oof_nested(neural_prob.reshape(-1, 1), y, groups_cv)
        X_gl = build_matrix(wave_df, neural_prob, GLITE_COLS)
        gl_prob, gl_pred = fit_lr_oof_nested(X_gl, y, groups_cv)

        disagreement = disagreement_abs_pr if name == "1AVB" else disagreement_abs_qrs
        valid = ~np.isnan(disagreement)
        terciles = np.nanpercentile(disagreement[valid], [33.33, 66.67])
        bins = np.full(len(y), -1, dtype=int)
        bins[valid & (disagreement <= terciles[0])] = 0
        bins[valid & (disagreement > terciles[0]) & (disagreement <= terciles[1])] = 1
        bins[valid & (disagreement > terciles[1])] = 2

        bin_out = {}
        for b, bname in enumerate(["low_disagreement", "medium_disagreement", "high_disagreement"]):
            idx = np.where(bins == b)[0]
            if len(idx) == 0:
                continue
            fm, ffa, bm, bfa = fixed_broken(a0_pred[idx], gl_pred[idx], y[idx])
            net = (fm + ffa) - (bm + bfa)
            net_boot = []
            for boot_idx in boot_index_sets:
                sub = np.intersect1d(boot_idx, idx, assume_unique=False)
                if len(sub) == 0:
                    net_boot.append(np.nan); continue
                fmb, ffab, bmb, bfab = fixed_broken(a0_pred[sub], gl_pred[sub], y[sub])
                net_boot.append((fmb + ffab) - (bmb + bfab))
            bin_out[bname] = {
                "n": int(len(idx)), "disagreement_range_ms": [round(float(disagreement[idx].min()), 1), round(float(disagreement[idx].max()), 1)],
                "net": int(net), "net_per_1000": round(1000 * net / len(idx), 2),
                "net_95ci": [float(np.nanpercentile(net_boot, 2.5)), float(np.nanpercentile(net_boot, 97.5))],
            }
        impact2[name] = bin_out
        print(f"  {name}: " + ", ".join(f"{k}: net/1000={v['net_per_1000']}" for k, v in bin_out.items()), flush=True)
    report["impact_2_net_gain_vs_disagreement"] = impact2

    with open(OUT_JSON, "w") as f:
        json.dump(report, f, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(f"\nWrote {OUT_JSON}")
    print(f"Plots in {PLOT_DIR}/")
    print("Wave model NOT corrected or retrained - report only.")


if __name__ == "__main__":
    main()

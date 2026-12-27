"""Post-hoc diagnostics on the already-committed Chapman result
(scripts/48_chapman_score.py, results/48_chapman_score.json). Requested
after the result was seen, to explain WHY Ribeiro+G-lite failed and
ResNet+G-lite's "success" was a cut-off trade.

No refit, no rescoring, no new cut-offs, no change to any frozen
artifact. Every number here is either read straight from already-frozen
predictions/measurements, or recomputed by the IDENTICAL already-
committed functions (scripts/31_final_test.py, scripts/48_chapman_score.py,
scripts/13_lead_order_check.py) applied only to already-decided data.
This is analysis of a result that stands, not a new test.

Professor's fifth review, verbatim:
  1. BASELINE: AUROC of A0 for each diagnosis/classifier, beside PTB-XL.
  2. SIGNALS: amplitude per lead + Einthoven/Goldberger lead relationships
     (aVR/aVL/aVF from I/II), vs PTB-XL.
  3. MEASUREMENTS: PR/QRS/HR distributions + missing rates, labelled vs
     unlabelled, vs PTB-XL. Is PR longer in 1AVB, QRS wider in RBBB/LBBB?
  4. EXCLUSIONS: the 1,786 records by reason and by diagnosis.
  5. LABELS: positives per diagnosis, prevalence vs PTB-XL.
  6. WHERE IT FAILED: net, fixed/broken by diagnosis, split into missed
     cases and false alarms.

PTB-XL comparisons use folds 1-8 (already unlocked, never locked) -
folds 9/10 are not reopened for this.
"""
import importlib.util
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import wfdb
from sklearn.metrics import roc_auc_score

SPEC31 = importlib.util.spec_from_file_location("final_test_31", "scripts/31_final_test.py")
m = importlib.util.module_from_spec(SPEC31)
SPEC31.loader.exec_module(m)

SPEC48 = importlib.util.spec_from_file_location("chapman_score_48", "scripts/48_chapman_score.py")
m48 = importlib.util.module_from_spec(SPEC48)
SPEC48.loader.exec_module(m48)

SPEC13 = importlib.util.spec_from_file_location("lead_order_13", "scripts/13_lead_order_check.py")
m13 = importlib.util.module_from_spec(SPEC13)
SPEC13.loader.exec_module(m13)

from src.data.chapman_loader import CHAPMAN_LEAD_ORDER, ChapmanRecordError, read_record
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER, load_metadata

assert CHAPMAN_LEAD_ORDER == PTBXL_LEAD_ORDER  # one lead-check routine serves both

PTBXL_DIR = "data/raw/ptbxl"
FIT_FOLDS8 = tuple(range(1, 9))
FREEZE_DIR = m.FREEZE_DIR / m48.TAG
EXCL_CSV = "results/46_chapman_exclusions.csv"
SCORE_JSON = Path("results/48_chapman_score.json")
OUT_JSON = Path("results/49_chapman_diagnostics.json")
SAMPLE_N = 1000
SEED = 42


def chapman_labels(df, name):
    return np.array([1 if m48.SNOMED[name] in str(r).split(",") else 0 for r in df["dx_codes"]])


def verify_checksums():
    manifest = json.loads((FREEZE_DIR / "manifest.json").read_text())
    for fname, expected in manifest["files"].items():
        actual = m.sha256_file(FREEZE_DIR / fname)
        if actual != expected:
            raise SystemExit(f"CHECKSUM MISMATCH on {fname}. Refusing to analyze.")
    print(f"'{m48.TAG}' checksums verified ({len(manifest['files'])} files) - result unchanged.")


def item1_baseline_auroc(df):
    out = {}
    for label in ["ribeiro", "resnet"]:
        sub, meta, _, _ = m.load_fit_frame(label, FIT_FOLDS8)
        out[label] = {}
        for model_cls, scp_code, name in m.DIAGNOSES:
            y_ptb = m.positive_label(meta, scp_code).to_numpy().astype(int)
            prob_ptb = sub[model_cls].to_numpy()
            y_chap = chapman_labels(df, name)
            prob_chap = df[f"{label}_{model_cls}"].to_numpy()
            out[label][name] = {
                "ptbxl_folds1to8_auroc": float(roc_auc_score(y_ptb, prob_ptb)),
                "ptbxl_n": int(len(y_ptb)), "ptbxl_n_pos": int(y_ptb.sum()),
                "chapman_auroc": float(roc_auc_score(y_chap, prob_chap)),
                "chapman_n": int(len(y_chap)), "chapman_n_pos": int(y_chap.sum()),
            }
            print(f"  {label}/{name}: AUROC ptbxl(f1-8)={out[label][name]['ptbxl_folds1to8_auroc']:.4f}  "
                  f"chapman={out[label][name]['chapman_auroc']:.4f}")
    return out


def lead_identity_check(p_signal, lead_order):
    i = lead_order.index("I"); ii = lead_order.index("II")
    I, II = p_signal[:, i], p_signal[:, ii]
    computed = {"AVR": -(I + II) / 2, "AVL": I - II / 2, "AVF": II - I / 2}
    out = {}
    for name, sig in computed.items():
        r, rmse, rel = m13.corr_and_rmse(sig, p_signal[:, lead_order.index(name)])
        out[name] = {"corr": r, "rel_rmse": rel}
    return out


def item2_signals(df):
    rng = np.random.RandomState(SEED)
    chap_ids = rng.choice(df.index.to_numpy(), size=min(SAMPLE_N, len(df)), replace=False)
    meta_full = load_metadata(PTBXL_DIR)
    meta18 = meta_full[meta_full["strat_fold"].isin(FIT_FOLDS8)]
    ptb_rows = meta18.sample(n=min(SAMPLE_N, len(meta18)), random_state=SEED)

    def collect(ids_iter, reader, label):
        amp = {lead: [] for lead in CHAPMAN_LEAD_ORDER}
        identity = {"AVR": {"corr": [], "rel_rmse": []}, "AVL": {"corr": [], "rel_rmse": []}, "AVF": {"corr": [], "rel_rmse": []}}
        n_fail = 0
        for key in ids_iter:
            try:
                ps = reader(key)
            except Exception:
                n_fail += 1
                continue
            for li, lead in enumerate(CHAPMAN_LEAD_ORDER):
                amp[lead].append(float(np.ptp(ps[:, li])))
            ic = lead_identity_check(ps, CHAPMAN_LEAD_ORDER)
            for name in identity:
                identity[name]["corr"].append(ic[name]["corr"])
                identity[name]["rel_rmse"].append(ic[name]["rel_rmse"])
        amp_stats = {lead: {"median_mV": float(np.median(v)), "iqr_mV": [float(np.percentile(v, 25)), float(np.percentile(v, 75))]}
                     for lead, v in amp.items()}
        identity_stats = {name: {"mean_corr": float(np.mean(d["corr"])), "mean_rel_rmse": float(np.mean(d["rel_rmse"]))}
                           for name, d in identity.items()}
        print(f"  {label}: n_read={len(amp['I'])} n_fail={n_fail}  "
              f"lead-identity mean corr AVR/AVL/AVF = "
              f"{identity_stats['AVR']['mean_corr']:.4f}/{identity_stats['AVL']['mean_corr']:.4f}/{identity_stats['AVF']['mean_corr']:.4f}")
        return {"n_sampled": int(len(amp['I']) + n_fail), "n_read_ok": len(amp['I']), "n_read_fail": n_fail,
                "amplitude_mV": amp_stats, "lead_identity": identity_stats}

    chap_stats = collect(chap_ids, lambda rid: read_record(rid)["p_signal"], "Chapman (sample)")
    ptb_stats = collect(ptb_rows.iterrows(),
                         lambda item: wfdb.rdrecord(f"{PTBXL_DIR}/{item[1]['filename_hr']}").p_signal,
                         "PTB-XL folds 1-8 (sample)")
    return {"sample_size_requested": SAMPLE_N, "chapman": chap_stats, "ptbxl_folds1to8": ptb_stats}


def item3_measurements(df, wave_df):
    _, meta, _, wave_ptb = m.load_fit_frame("ribeiro", FIT_FOLDS8)
    out = {"chapman": {}, "ptbxl_folds1to8": {}}

    def describe(wave_df_, y_, col):
        vals = wave_df_[col].to_numpy(dtype=float)
        miss = wave_df_[f"{col}_missing"].to_numpy(dtype=float)
        pos_v, neg_v = vals[y_ == 1], vals[y_ == 0]
        pos_m, neg_m = miss[y_ == 1], miss[y_ == 0]
        return {
            "n_pos": int((y_ == 1).sum()), "n_neg": int((y_ == 0).sum()),
            "pos_median": float(np.nanmedian(pos_v)) if len(pos_v) else None,
            "pos_iqr": [float(np.nanpercentile(pos_v, 25)), float(np.nanpercentile(pos_v, 75))] if len(pos_v) else None,
            "neg_median": float(np.nanmedian(neg_v)) if len(neg_v) else None,
            "neg_iqr": [float(np.nanpercentile(neg_v, 25)), float(np.nanpercentile(neg_v, 75))] if len(neg_v) else None,
            "pos_missing_rate": float(np.mean(pos_m)) if len(pos_m) else None,
            "neg_missing_rate": float(np.mean(neg_m)) if len(neg_m) else None,
        }

    for model_cls, scp_code, name in m.DIAGNOSES:
        col = "PR_Int_Global" if name == "1AVB" else "QRS_Dur_Global"
        y_chap = chapman_labels(df, name)
        y_ptb = m.positive_label(meta, scp_code).to_numpy().astype(int)
        chap_d = describe(wave_df, y_chap, col)
        ptb_d = describe(wave_ptb, y_ptb, col)
        chap_d["measure"] = ptb_d["measure"] = col
        chap_d["expected_direction_holds"] = (chap_d["pos_median"] is not None and chap_d["neg_median"] is not None
                                               and chap_d["pos_median"] > chap_d["neg_median"])
        ptb_d["expected_direction_holds"] = (ptb_d["pos_median"] is not None and ptb_d["neg_median"] is not None
                                              and ptb_d["pos_median"] > ptb_d["neg_median"])
        out["chapman"][name] = chap_d
        out["ptbxl_folds1to8"][name] = ptb_d
        print(f"  {name} ({col}): chapman pos_median={chap_d['pos_median']} neg_median={chap_d['neg_median']} "
              f"(longer/wider in positives: {chap_d['expected_direction_holds']})  "
              f"ptbxl pos_median={ptb_d['pos_median']} neg_median={ptb_d['neg_median']} "
              f"(longer/wider in positives: {ptb_d['expected_direction_holds']})")
    return out


def item4_exclusions():
    excl = pd.read_csv(EXCL_CSV)
    by_reason_total = excl["reason"].value_counts().to_dict()
    reason_map = dict(zip(excl["record_id"], excl["reason"]))
    counts = {name: {r: 0 for r in by_reason_total} for _, _, name in m.DIAGNOSES}
    no_dx_readable = 0
    for rid in excl["record_id"]:
        try:
            dx = read_record(rid)["dx_codes"]
        except ChapmanRecordError:
            no_dx_readable += 1
            continue
        for _, _, name in m.DIAGNOSES:
            if m48.SNOMED[name] in dx:
                counts[name][reason_map[rid]] += 1
    print(f"  total excluded={len(excl)}  by_reason={by_reason_total}  no_dx_readable={no_dx_readable}")
    for name, c in counts.items():
        print(f"    {name} positives among excluded: {c}")
    return {"total_excluded": int(len(excl)), "by_reason_total": by_reason_total,
            "by_reason_and_diagnosis": counts, "excluded_no_dx_readable": no_dx_readable}


def item5_labels(df):
    meta_full = load_metadata(PTBXL_DIR)
    out = {}
    n_chap, n_ptb = len(df), len(meta_full)
    for _, scp_code, name in m.DIAGNOSES:
        y_chap = chapman_labels(df, name)
        y_ptb = m.positive_label(meta_full, scp_code).to_numpy().astype(int)
        out[name] = {
            "chapman_n_pos": int(y_chap.sum()), "chapman_n": n_chap,
            "chapman_prevalence_pct": 100.0 * y_chap.sum() / n_chap,
            "ptbxl_n_pos": int(y_ptb.sum()), "ptbxl_n": n_ptb,
            "ptbxl_prevalence_pct": 100.0 * y_ptb.sum() / n_ptb,
        }
        print(f"  {name}: chapman {y_chap.sum()}/{n_chap} ({out[name]['chapman_prevalence_pct']:.2f}%)  "
              f"ptbxl(all 10 folds) {y_ptb.sum()}/{n_ptb} ({out[name]['ptbxl_prevalence_pct']:.2f}%)")
    return out


def item6_failure_breakdown(df, wave_df):
    out = {}
    for label in ["ribeiro", "resnet"]:
        out[label] = {}
        for model_cls, scp_code, name in m.DIAGNOSES:
            art = joblib.load(FREEZE_DIR / f"{label}_{name}.joblib")
            y = chapman_labels(df, name)
            np_score = df[f"{label}_{model_cls}"].to_numpy()
            _, a0_pred = m.apply_artifact("A0", art["A0"], None, wave_df, np_score)
            _, pred = m.apply_artifact("G_lite_wave", art["G_lite_wave"], None, wave_df, np_score)
            fm, ffa, bm, bfa = m.fixed_broken(a0_pred, pred, y)
            net = (fm + ffa) - (bm + bfa)
            out[label][name] = {
                "fixed_missed_case_now_caught": fm, "fixed_false_alarm_now_removed": ffa,
                "broken_true_case_now_missed": bm, "broken_new_false_alarm": bfa,
                "fixed_total": fm + ffa, "broken_total": bm + bfa, "net": net,
            }
            print(f"  {label}/{name}: fixed(miss->caught={fm}, FA->removed={ffa})  "
                  f"broken(case->missed={bm}, new FA={bfa})  net={net}")
    return out


def verify_against_committed_score(r6):
    """The committed result (results/48_chapman_score.json) already stores
    fixed_total/broken_total/net_point per diagnosis. This breakdown must
    sum back to those exact numbers - if it doesn't, something here
    diverges from the committed result and must stop, not be reported."""
    committed = json.loads(SCORE_JSON.read_text())
    for label in ["ribeiro", "resnet"]:
        for _, _, name in m.DIAGNOSES:
            c = committed["classifiers"][label]["per_diagnosis"][name]["G_lite_wave"]
            d = r6[label][name]
            if (d["fixed_total"], d["broken_total"], d["net"]) != (c["fixed_total"], c["broken_total"], c["net_point"]):
                raise SystemExit(f"MISMATCH vs committed result at {label}/{name}: "
                                  f"recomputed {d} vs committed fixed_total={c['fixed_total']} "
                                  f"broken_total={c['broken_total']} net_point={c['net_point']}")
    print("  item 6 breakdown matches results/48_chapman_score.json exactly (fixed_total, broken_total, net).")


def main():
    verify_checksums()
    df, wave_df = m48.load_chapman_frame()
    n_total = len(df)
    print(f"Chapman included records: {n_total}\n")

    print("=== Item 1: baseline AUROC ===")
    r1 = item1_baseline_auroc(df)

    print("\n=== Item 2: signals (amplitude + lead identity) ===")
    r2 = item2_signals(df)

    print("\n=== Item 3: measurements (PR/QRS/HR, labelled vs unlabelled) ===")
    r3 = item3_measurements(df, wave_df)

    print("\n=== Item 4: exclusions by reason and diagnosis ===")
    r4 = item4_exclusions()

    print("\n=== Item 5: label prevalence ===")
    r5 = item5_labels(df)

    print("\n=== Item 6: where it failed (fixed/broken split) ===")
    r6 = item6_failure_breakdown(df, wave_df)
    verify_against_committed_score(r6)

    report = {
        "tag": m48.TAG, "n_chapman_included": n_total,
        "item1_baseline_auroc": r1, "item2_signals": r2, "item3_measurements": r3,
        "item4_exclusions": r4, "item5_labels": r5, "item6_failure_breakdown": r6,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()

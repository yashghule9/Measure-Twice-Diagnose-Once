"""Step A4: for 1AVB, folds 1-8 only -
- PR distribution (labelled vs unlabelled records)
- whether 12SL, Uni-G and ECGDeli's PR measurements agree with each other
- how many of the PR>200ms-but-not-labelled-1AVB records are actually AFIB
  (AFIB has no true P wave, so an automated "PR interval" there is
  measuring something other than AV conduction - a likely source of the
  75.2% disagreement found in reports/08).
"""
import json
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import TRAIN_FOLDS
from src.data.ptbxlplus_loader import load_source

PTBXL_DIR = "data/raw/ptbxl"
PTBXLPLUS_DIR = "data/raw/ptbxlplus"


def pct(a, b):
    return 100 * a / b if b else float("nan")


def main():
    meta = load_metadata(PTBXL_DIR)
    meta8 = meta[meta["strat_fold"].isin(TRAIN_FOLDS)]
    y_1avb = positive_label(meta8, "1AVB").to_numpy().astype(bool)
    y_afib = positive_label(meta8, "AFIB").to_numpy().astype(bool)

    sources = {}
    for src in ["12sl", "unig", "ecgdeli"]:
        df = load_source(PTBXLPLUS_DIR, src)
        col = "PR_Int_Global" if "PR_Int_Global" in df.columns else None
        sources[src] = df[col].reindex(meta8.index) if col else pd.Series(np.nan, index=meta8.index)
        print(f"{src}: PR_Int_Global present={col is not None}, "
              f"missing_rate={sources[src].isna().mean()*100:.2f}%")

    pr = sources["unig"]  # chosen main source
    has_pr = pr.notna().to_numpy()
    pr_val = pr.to_numpy()

    report = {}

    print("\n=== PR distribution (Uni-G), folds 1-8 ===")
    for label_name, mask in [("labelled 1AVB", y_1avb), ("NOT labelled 1AVB", ~y_1avb)]:
        vals = pr_val[mask & has_pr]
        stats = {
            "n": int(mask.sum()), "n_with_pr": int((mask & has_pr).sum()),
            "mean": float(np.mean(vals)), "median": float(np.median(vals)),
            "p5": float(np.percentile(vals, 5)), "p25": float(np.percentile(vals, 25)),
            "p75": float(np.percentile(vals, 75)), "p95": float(np.percentile(vals, 95)),
            "pct_over_200": float((vals > 200).mean() * 100),
        }
        report[f"pr_distribution_{label_name.replace(' ', '_')}"] = stats
        print(f"  {label_name}: n={stats['n']} mean={stats['mean']:.1f} median={stats['median']:.1f} "
              f"p5={stats['p5']:.1f} p25={stats['p25']:.1f} p75={stats['p75']:.1f} p95={stats['p95']:.1f} "
              f"%>200ms={stats['pct_over_200']:.1f}%")

    print("\n=== Cross-source agreement on PR (folds 1-8, pairwise, where both present) ===")
    agree = {}
    pairs = [("12sl", "unig"), ("12sl", "ecgdeli"), ("unig", "ecgdeli")]
    for a, b in pairs:
        both = sources[a].notna() & sources[b].notna()
        va, vb = sources[a][both].to_numpy(), sources[b][both].to_numpy()
        corr = float(np.corrcoef(va, vb)[0, 1]) if len(va) > 1 else float("nan")
        mae = float(np.mean(np.abs(va - vb)))
        # agreement on the clinical call itself (>200ms yes/no)
        call_a, call_b = va > 200, vb > 200
        pct_agree_call = float((call_a == call_b).mean() * 100)
        agree[f"{a}_vs_{b}"] = {"n_both_present": int(both.sum()), "corr": corr, "mae_ms": mae,
                                  "pct_agree_on_gt200ms_call": pct_agree_call}
        print(f"  {a} vs {b}: n={int(both.sum())} corr={corr:.3f} MAE={mae:.1f}ms "
              f"agree_on_>200ms_call={pct_agree_call:.1f}%")
    report["cross_source_agreement"] = agree

    print("\n=== AFIB overlap in the PR>200ms-but-not-1AVB discrepancy ===")
    discrepant = has_pr & (pr_val > 200) & ~y_1avb
    n_discrepant = int(discrepant.sum())
    n_discrepant_afib = int((discrepant & y_afib).sum())
    report["discrepancy_afib_check"] = {
        "n_pr_over_200_not_labelled_1avb": n_discrepant,
        "n_of_those_that_are_afib": n_discrepant_afib,
        "pct_afib": pct(n_discrepant_afib, n_discrepant),
    }
    print(f"  {n_discrepant} records have PR>200ms but no 1AVB label; "
          f"{n_discrepant_afib} ({pct(n_discrepant_afib, n_discrepant):.1f}%) of those are AFIB")

    with open("results/18_1avb_measurement_check.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\nWrote results/18_1avb_measurement_check.json")


if __name__ == "__main__":
    main()

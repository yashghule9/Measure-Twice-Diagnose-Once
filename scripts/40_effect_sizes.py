"""Effect sizes, item 4 of the professor's review: net per 1,000 ECGs,
change in F1 and AUPRC, and percentage of A0's own errors removed - all
with intervals, derived from results/36_diagnosis_wise_report.json
(already-computed, nothing refit). net_per_1000 and errors_removed_pct
are positive-linear rescalings of net (by 1000/n and 100/A0_errors), so
their 95% CI is the same rescaling of net's own already-bootstrapped CI -
no new bootstrap draws are needed or made here.

Units fix (professor's second review, 2026-12-27): pooled net sums one
net value per diagnosis per ECG, i.e. per ECG-diagnosis decision (3
decisions per ECG, for 3 diagnoses). Rescaling pooled net by
1000/pooled_n (pooled_n = 3 * n_ecgs) gives net per 1,000 *decisions*,
not per 1,000 ECGs. Both are reported below; "per 1,000 ECGs" uses
n_ecgs alone and is the one meant by that phrase everywhere else in this
project. Per-diagnosis net_per_1000 is unaffected (one decision per ECG
there), so it still means per 1,000 ECGs.
"""
import json

IN_JSON = "results/36_diagnosis_wise_report.json"
OUT_JSON = "results/40_effect_sizes.json"
SYSTEMS = ["C", "E", "G", "H", "G_lite_wave"]
DIAGS = ["1AVB", "CRBBB", "CLBBB"]


def rescale(point, ci, factor):
    return round(point * factor, 3), [round(ci[0] * factor, 3), round(ci[1] * factor, 3)]


def main():
    data = json.load(open(IN_JSON))
    out = {}
    for label in ["ribeiro", "resnet"]:
        per_diag = data[label]["per_diagnosis"]
        pooled_src = data[label]["pooled"]
        out[label] = {"per_diagnosis": {}, "pooled": {}}
        n_ecgs_per_diag = {per_diag[d]["n"] for d in DIAGS}
        assert len(n_ecgs_per_diag) == 1, "diagnoses have different n; pooled per-ECG rate needs one n_ecgs"
        n_ecgs = n_ecgs_per_diag.pop()
        pooled_n_decisions = sum(per_diag[d]["n"] for d in DIAGS)
        pooled_a0_errors = sum(per_diag[d]["A0"]["FP"] + per_diag[d]["A0"]["FN"] for d in DIAGS)
        for d in DIAGS:
            diag = per_diag[d]
            n = diag["n"]
            a0_errors = diag["A0"]["FP"] + diag["A0"]["FN"]
            out[label]["per_diagnosis"][d] = {}
            for s in SYSTEMS:
                if s not in diag:
                    continue
                sysd = diag[s]
                net_point, net_ci = sysd["net_point"], sysd["net_95ci"]
                net_per_1000, net_per_1000_ci = rescale(net_point, net_ci, 1000.0 / n)
                errors_removed_pct, errors_removed_ci = (
                    rescale(net_point, net_ci, 100.0 / a0_errors) if a0_errors else (None, [None, None])
                )
                out[label]["per_diagnosis"][d][s] = {
                    "n": n, "net_per_1000": net_per_1000, "net_per_1000_95ci": net_per_1000_ci,
                    "errors_removed_pct_of_A0_errors": errors_removed_pct, "errors_removed_pct_95ci": errors_removed_ci,
                    "F1_change": sysd["F1_change_vs_A0"], "F1_change_95ci": sysd["F1_change_95ci"],
                    "AUPRC_change": sysd["AUPRC_change_vs_A0"], "AUPRC_change_95ci": sysd["AUPRC_change_95ci"],
                }
        # Pooled: reuse script 36's own joint-bootstrap net_95ci (same draws summed
        # across diagnoses per draw, before taking percentiles) - summing each
        # diagnosis's separately-computed CI bounds would be a different, wrong
        # statistic, not a rescaling of anything already bootstrapped correctly.
        for s in SYSTEMS:
            if s not in pooled_src:
                continue
            net_point, net_ci = pooled_src[s]["net_point"], pooled_src[s]["net_95ci"]
            net_per_1000_ecgs, net_per_1000_ecgs_ci = rescale(net_point, net_ci, 1000.0 / n_ecgs)
            net_per_1000_decisions, net_per_1000_decisions_ci = rescale(net_point, net_ci, 1000.0 / pooled_n_decisions)
            errors_removed_pct, errors_removed_ci = (
                rescale(net_point, net_ci, 100.0 / pooled_a0_errors) if pooled_a0_errors else (None, [None, None])
            )
            out[label]["pooled"][s] = {
                "n_ecgs": n_ecgs, "n_decisions": pooled_n_decisions,
                "net_per_1000_ECGs": net_per_1000_ecgs, "net_per_1000_ECGs_95ci": net_per_1000_ecgs_ci,
                "net_per_1000_decisions": net_per_1000_decisions, "net_per_1000_decisions_95ci": net_per_1000_decisions_ci,
                "errors_removed_pct_of_A0_errors": errors_removed_pct, "errors_removed_pct_95ci": errors_removed_ci,
                "AUPRC_change": pooled_src[s]["AUPRC_change_point"], "AUPRC_change_95ci": pooled_src[s]["AUPRC_change_95ci"],
            }

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {OUT_JSON}")
    for label in out:
        print(f"\n=== {label} pooled ===")
        for s, v in out[label]["pooled"].items():
            print(f"  {s}: net/1000 ECGs={v['net_per_1000_ECGs']} {v['net_per_1000_ECGs_95ci']}  "
                  f"net/1000 decisions={v['net_per_1000_decisions']} {v['net_per_1000_decisions_95ci']}  "
                  f"errors_removed%={v['errors_removed_pct_of_A0_errors']} {v['errors_removed_pct_95ci']}")


if __name__ == "__main__":
    main()

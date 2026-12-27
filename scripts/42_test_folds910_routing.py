"""Tests the folds-9/10 file-routing code added to scripts/31_final_test.py
(professor's third review, item 4) WITHOUT reading any real fold-9/10
label, score, or summary. Builds stand-in files in the exact scripts/32,
33, 34 output format, but filled with already-unlocked fold 7 and fold 8
data (strat_fold relabeled 7->9, 8->10) - so scoring against them exercises
the new "folds9or10" code path while the records, and the labels pulled
for them, are the real fold-7/8 ones. If the routing code is correct, the
result must equal results/31_final_test_score_rehearsal_f1to6.json (folds
1-6 fit, folds 7/8 test) EXACTLY, since relabeling strat_fold on a copy of
the prediction CSVs changes nothing else about which record, or which
label, backs each row.

Also builds a deliberately broken stand-in (one row dropped) and checks
that scripts/31's new integrity checks stop the run instead of silently
scoring on a short dataset.

Loaded as a module via importlib because "31_final_test" is not a valid
Python module name (starts with a digit).
"""
import importlib.util
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, ".")

SPEC = importlib.util.spec_from_file_location("final_test_31", "scripts/31_final_test.py")
m = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(m)

TMP_DIR = Path("results/42_routing_test_tmp")
TMP_DIR.mkdir(exist_ok=True)
REHEARSAL_JSON = "results/31_final_test_score_rehearsal_f1to6.json"


def build_standin(source_csv, out_path, fold_a, fold_b, drop_one_row=False):
    df = pd.read_csv(source_csv, index_col="ecg_id")
    part_a = df[df["strat_fold"] == fold_a].copy()
    part_a["strat_fold"] = 9
    part_b = df[df["strat_fold"] == fold_b].copy()
    part_b["strat_fold"] = 10
    out = pd.concat([part_a, part_b])
    if drop_one_row:
        out = out.iloc[1:]
    out.to_csv(out_path)
    return len(part_a), len(part_b)


def build_standin_wave(out_path, fold_a, fold_b, drop_one_row=False):
    # results/03's wave CSV has no strat_fold column of its own - get fold
    # membership from the Ribeiro predictions CSV, which does.
    rib = pd.read_csv(m.RIBEIRO_CSV, index_col="ecg_id")
    wave = pd.read_csv(m.WAVE_CSV, index_col="ecg_id")
    wave = wave.join(rib[["strat_fold"]], how="inner")
    part_a = wave[wave["strat_fold"] == fold_a].copy()
    part_a["strat_fold"] = 9
    part_b = wave[wave["strat_fold"] == fold_b].copy()
    part_b["strat_fold"] = 10
    out = pd.concat([part_a, part_b])
    cols = ["strat_fold"] + [c for c in out.columns if c != "strat_fold"]
    out = out[cols]
    if drop_one_row:
        out = out.iloc[1:]
    out.to_csv(out_path)
    return len(part_a), len(part_b)


def run_clean_test():
    print("=== Clean synthetic test: fold 7 -> pretend fold 9, fold 8 -> pretend fold 10 ===")
    n7_r, n8_r = build_standin(m.RIBEIRO_CSV, TMP_DIR / "ribeiro_910.csv", 7, 8)
    n7_s, n8_s = build_standin(m.RESNET_CSV, TMP_DIR / "resnet_910.csv", 7, 8)
    n7_w, n8_w = build_standin_wave(TMP_DIR / "wave_910.csv", 7, 8)
    print(f"ribeiro: fold7->9 n={n7_r}, fold8->10 n={n8_r}")
    print(f"resnet:  fold7->9 n={n7_s}, fold8->10 n={n8_s}")
    print(f"wave:    fold7->9 n={n7_w}, fold8->10 n={n8_w}")
    assert n7_r == n7_s == n7_w, "fold-7 sizes disagree across sources before relabeling"
    assert n8_r == n8_s == n8_w, "fold-8 sizes disagree across sources before relabeling"

    # Monkeypatch the module's file-path constants and expected-count
    # constants to point at these synthetic, self-consistent files -
    # production code (FOLD9_EXPECTED_N=2183, FOLD10_EXPECTED_N=2198) is
    # never touched; only this throwaway in-process module instance is.
    m.RIBEIRO_CSV_910 = str(TMP_DIR / "ribeiro_910.csv")
    m.RESNET_CSV_910 = str(TMP_DIR / "resnet_910.csv")
    m.WAVE_CSV_910 = str(TMP_DIR / "wave_910.csv")
    m.FOLD9_EXPECTED_N = n7_r
    m.FOLD10_EXPECTED_N = n8_r

    class Args:
        tag = "rehearsal_f1to6"
        test_folds = "9,10"
        allow_fold9 = True
        allow_fold10 = True

    # cmd_score writes to results/31_final_test_score_<tag>.json - the
    # SAME path as the real rehearsal result, since this reuses the
    # rehearsal's own tag/artifacts on purpose. Back up the real file by
    # a byte-exact copy, and load its numbers, BEFORE calling cmd_score
    # (caught this exact overwrite bug on the first run of this script -
    # the real rehearsal file was restored from git afterward; this
    # backup/restore makes a repeat run safe without needing git).
    backup_path = "results/42_routing_test_tmp/rehearsal_f1to6_REAL_backup.json"
    shutil.copy(REHEARSAL_JSON, backup_path)
    expected = json.loads(Path(REHEARSAL_JSON).read_text())

    orig_tag = Args.tag
    out_path_patch = "results/42_routing_test_tmp/score_output.json"
    m.cmd_score(Args)
    produced_path = f"results/31_final_test_score_{orig_tag}.json"
    produced = json.loads(Path(produced_path).read_text())
    Path(produced_path).rename(out_path_patch)
    shutil.copy(backup_path, REHEARSAL_JSON)

    mismatches = []
    for label in ["ribeiro", "resnet"]:
        for sysname in ["C", "E", "G", "H", "G_lite_wave"]:
            a = produced[label]["pooled"][sysname]
            b = expected[label]["pooled"][sysname]
            if a["net_point"] != b["net_point"] or a["net_95ci"] != b["net_95ci"]:
                mismatches.append((label, sysname, a["net_point"], b["net_point"]))

    if mismatches:
        print("MISMATCH vs the real rehearsal - routing code is NOT equivalent:")
        for row in mismatches:
            print(" ", row)
        sys.exit(1)
    print("PASSED: synthetic folds-9/10 routing reproduces the real folds-7/8 rehearsal EXACTLY.")
    print(f"(Full comparison output moved to {out_path_patch}, not the real rehearsal file.)")


def run_corruption_test():
    print()
    print("=== Corruption test: one row dropped from the Ribeiro stand-in ===")
    build_standin(m.RIBEIRO_CSV, TMP_DIR / "ribeiro_910_broken.csv", 7, 8, drop_one_row=True)
    build_standin(m.RESNET_CSV, TMP_DIR / "resnet_910.csv", 7, 8)
    build_standin_wave(TMP_DIR / "wave_910.csv", 7, 8)
    m.RIBEIRO_CSV_910 = str(TMP_DIR / "ribeiro_910_broken.csv")
    m.RESNET_CSV_910 = str(TMP_DIR / "resnet_910.csv")
    m.WAVE_CSV_910 = str(TMP_DIR / "wave_910.csv")
    # Leave FOLD9/10_EXPECTED_N at the correct (undropped) size, so the
    # dropped row is exactly what the count check should catch.

    class Args:
        tag = "rehearsal_f1to6"
        test_folds = "9,10"
        allow_fold9 = True
        allow_fold10 = True

    try:
        m.cmd_score(Args)
    except m.SourceIntegrityError as e:
        print(f"PASSED: a dropped row was caught and stopped the run: {e}")
        return
    except SystemExit:
        print("PASSED: a dropped row caused the run to exit (checksum/overlap refusal or similar).")
        return
    print("FAILED: a dropped row did NOT stop the run.", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    run_clean_test()
    run_corruption_test()

"""Run a saved ResNet checkpoint (checkpoints/resnet/{tag}.pt) on an
explicit list of records, loading signals fresh from PTB-XL rather than
the folds-1-8-only signal cache - the not-yet-written inference step
final_test_plan.md's freeze package flagged as missing for the ResNet.

    python scripts/33_predict_resnet_folds.py --reproduce-test
        For each of the 4 CV checkpoints (cv0..cv3), runs inference on a
        100-record sample of THAT checkpoint's OWN held-out fold pair
        (configs/resnet.yaml's splits) and diffs against the already-saved
        out-of-fold predictions for those same records
        (results/23_resnet_oof_predictions_folds1to8.csv). Software test
        only - all folds used are already-unlocked folds 1-8.

    python scripts/33_predict_resnet_folds.py --checkpoint final --folds 9,10 --allow-fold9 --allow-fold10
        The real run - NOT executed by this session; folds 9/10 stay
        locked until Parth says GO. Uses the "final" checkpoint, trained
        on all of folds 1-8 with no validation set at all (confirmed below).
"""
import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import wfdb
import yaml

sys.path.insert(0, ".")
from src.data.folds import filter_folds
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER, load_metadata
from src.neural.resnet1d import ResNet1d

CFG = yaml.safe_load(open("configs/resnet.yaml"))
LABELS = CFG["labels"]
OUT_COLUMNS = ["1dAVb", "RBBB", "LBBB"]
PTBXL_DIR = Path("data/raw/ptbxl")
CKPT_DIR = Path("checkpoints/resnet")
OOF_CSV = "results/23_resnet_oof_predictions_folds1to8.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_signals(meta_sub):
    """Same per-record checks as scripts/22_build_signal_cache.py, built
    fresh for exactly the given records (not the folds-1-8 cache)."""
    n = len(meta_sub)
    out = np.zeros((n, 12, 5000), dtype=np.int16)
    for i, name in enumerate(meta_sub["filename_hr"]):
        path = str(PTBXL_DIR / name)
        h = wfdb.rdheader(path)
        assert h.fs == 500 and h.sig_len == 5000, path
        assert [s.upper() for s in h.sig_name] == PTBXL_LEAD_ORDER, path
        assert set(h.fmt) == {"16"} and set(h.adc_gain) == {1000.0} and set(h.baseline) == {0}, path
        x = np.fromfile(path + ".dat", dtype="<i2").reshape(5000, 12)
        assert not (x == -32768).any(), f"missing-sample marker in {path}"
        out[i] = x.T
    return out


@torch.no_grad()
def predict(model, x, mean, std):
    model.eval()
    probs = []
    for b in np.array_split(np.arange(len(x)), math.ceil(len(x) / 256)):
        xb = (torch.from_numpy(x[b]).float().to(DEVICE) - mean) / std
        probs.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(probs)


def load_checkpoint(tag):
    state = torch.load(CKPT_DIR / f"{tag}.pt", map_location=DEVICE, weights_only=False)
    model = ResNet1d(n_labels=len(LABELS)).to(DEVICE)
    key = "best_model" if state.get("best_model") is not None else "model"
    model.load_state_dict(state[key])
    return model, state["mean"].to(DEVICE), state["std"].to(DEVICE)


def reproduce_test():
    existing = pd.read_csv(OOF_CSV, index_col="ecg_id")
    meta = load_metadata(PTBXL_DIR)
    rng = np.random.RandomState(42)
    all_ok = True
    for i, split in enumerate(CFG["splits"]):
        tag = f"cv{i}"
        held = split["held_out"]
        held_rows = existing[existing["strat_fold"].isin(held)]
        sample_ids = rng.choice(held_rows.index.to_numpy(), size=min(100, len(held_rows)), replace=False)
        sample_meta = meta.loc[sample_ids]
        print(f"[{tag}] held_out={held}: testing on {len(sample_ids)} of its {len(held_rows)} OOF records")
        model, mean, std = load_checkpoint(tag)
        x = load_signals(sample_meta)
        probs = predict(model, x, mean, std)
        old = existing.loc[sample_ids, OUT_COLUMNS].to_numpy(dtype=float)
        diff = np.abs(old - probs).max()
        print(f"  max|diff| vs saved OOF predictions: {diff:.6f}")
        if diff > 1e-4:
            print(f"  MISMATCH on {tag} - do not use this script for the real run until fixed.", file=sys.stderr)
            all_ok = False
    if all_ok:
        print("REPRODUCTION PASSED: script 33 reproduces the saved CV out-of-fold predictions.")
    else:
        sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reproduce-test", action="store_true")
    ap.add_argument("--checkpoint", default="final", choices=["cv0", "cv1", "cv2", "cv3", "final"])
    ap.add_argument("--folds", default="")
    ap.add_argument("--allow-fold9", action="store_true")
    ap.add_argument("--allow-fold10", action="store_true")
    args = ap.parse_args()

    if args.reproduce_test:
        reproduce_test()
        return

    folds = [int(x) for x in args.folds.split(",") if x]
    if not folds:
        print("Pass --folds or --reproduce-test.", file=sys.stderr)
        sys.exit(1)
    meta = load_metadata(PTBXL_DIR)
    sub = filter_folds(meta, folds, allow_fold9=args.allow_fold9, allow_fold10=args.allow_fold10)
    print(f"checkpoint={args.checkpoint} folds={folds}: {len(sub)} records")
    model, mean, std = load_checkpoint(args.checkpoint)
    x = load_signals(sub)
    probs = predict(model, x, mean, std)
    out = pd.DataFrame(probs, index=sub.index, columns=OUT_COLUMNS)
    out.insert(0, "strat_fold", sub["strat_fold"].to_numpy())
    tag = "".join(str(f) for f in sorted(folds))
    out_path = f"results/33_resnet_predictions_folds{tag}.csv"
    out.to_csv(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

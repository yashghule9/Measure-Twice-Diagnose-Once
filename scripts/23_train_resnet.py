"""Train the second classifier (configs/resnet.yaml) on folds 1-8. Resumable.

    python scripts/23_train_resnet.py --trial    # one epoch of split 0, timed, separate folder
    python scripts/23_train_resnet.py            # 4 CV runs, then the final folds-1-8 model

A checkpoint is written after every epoch; running the same command again
continues from it. Batch order depends only on (seed, epoch), so a resumed run
sees the same batches as an uninterrupted one.

Output columns use the Ribeiro file's names (1dAVb, RBBB, LBBB) so
scripts/21_unified_table.py reads either file unchanged; here they hold
1AVB, CRBBB and CLBBB probabilities.
"""
import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.folds import TRAIN_FOLDS, filter_folds
from src.data.ptbxl_loader import load_metadata, positive_label
from src.neural.resnet1d import ResNet1d

CFG = yaml.safe_load(open("configs/resnet.yaml"))
LABELS = CFG["labels"]
OUT_COLUMNS = ["1dAVb", "RBBB", "LBBB"]
BATCH = CFG["batch_size"]
SEED = CFG["seed"]
OOF_CSV = Path("results/23_resnet_oof_predictions_folds1to8.csv")
LOG_JSON = Path("results/23_resnet_training.json")
DEVICE = "cuda"


def load_data():
    meta = filter_folds(load_metadata("data/raw/ptbxl"), TRAIN_FOLDS)
    ids = np.load("data/cache/ptbxl_folds1to8_ecg_ids.npy")
    assert (ids == meta.index.to_numpy()).all(), "signal cache does not match metadata order"
    x = torch.from_numpy(np.load("data/cache/ptbxl_folds1to8_int16.npy")).to(DEVICE)
    y = np.column_stack([positive_label(meta, c) for c in LABELS]).astype(np.float32)
    return meta, x, y


def norm_stats(x, idx):
    """Per-lead mean/std over the given records, in batches so it fits on the GPU."""
    s, s2, n = torch.zeros(12, dtype=torch.float64, device=DEVICE), torch.zeros(12, dtype=torch.float64, device=DEVICE), 0
    for b in np.array_split(idx, math.ceil(len(idx) / 512)):
        v = x[torch.as_tensor(b, device=DEVICE)].double()
        s += v.sum((0, 2)); s2 += (v ** 2).sum((0, 2)); n += v.shape[0] * v.shape[2]
    mean = s / n
    return mean.float().view(1, 12, 1), (s2 / n - mean ** 2).sqrt().float().view(1, 12, 1)


def batch_of(x, b, mean, std):
    return (x[torch.as_tensor(b, device=DEVICE)].float() - mean) / std


@torch.no_grad()
def predict(model, x, idx, mean, std):
    model.eval()
    return np.concatenate([torch.sigmoid(model(batch_of(x, b, mean, std))).double().cpu().numpy()
                           for b in np.array_split(idx, math.ceil(len(idx) / 256))])


def macro_auprc(y, p):
    return float(np.mean([average_precision_score(y[:, i], p[:, i]) for i in range(y.shape[1])]))


def save_atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def final_schedule(histories):
    """The rule in configs/resnet.yaml, applied to the 4 CV histories."""
    best = [max(h, key=lambda r: r["val_macro_auprc"])["epoch"] for h in histories]
    epochs = math.floor(statistics.median(best) + 0.5)
    lrs = [statistics.median_low([h[min(e, len(h)) - 1]["lr"] for h in histories]) for e in range(1, epochs + 1)]
    return best, epochs, lrs


def train(tag, x, y, train_idx, val_idx, ckpt_dir, max_epochs, lrs=None):
    """val_idx=None -> fixed schedule `lrs`, keep the last epoch (final model)."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / f"{tag}.pt"
    mean, std = norm_stats(x, train_idx)
    y_t = torch.from_numpy(y).to(DEVICE)
    pos = y[train_idx].sum(0)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(train_idx) - pos) / pos, device=DEVICE))

    torch.manual_seed(SEED)
    model = ResNet1d(n_labels=len(LABELS)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    sched = None if lrs else torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=CFG["lr_schedule"]["factor"], patience=CFG["lr_schedule"]["patience"])
    state = {"epoch": 0, "history": [], "best": -1.0, "best_model": None, "done": False}
    if path.exists():
        state = torch.load(path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        if sched:
            sched.load_state_dict(state["sched"])
        print(f"[{tag}] resumed after epoch {state['epoch']}", flush=True)

    while not state["done"] and state["epoch"] < max_epochs:
        e = state["epoch"] + 1
        t0 = time.time()
        if lrs:
            opt.param_groups[0]["lr"] = lrs[e - 1]
        lr = opt.param_groups[0]["lr"]
        order = np.random.default_rng([SEED, e]).permutation(train_idx)
        model.train()
        total = torch.zeros((), device=DEVICE)
        for b in np.array_split(order, math.ceil(len(order) / BATCH)):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_of(x, b, mean, std)), y_t[torch.as_tensor(b, device=DEVICE)])
            loss.backward()
            opt.step()
            total += loss.detach() * len(b)
        train_loss = float(total) / len(order)
        assert math.isfinite(train_loss), f"[{tag}] loss is not finite at epoch {e}"
        rec = {"epoch": e, "lr": lr, "train_loss": train_loss}
        if val_idx is not None:
            p = predict(model, x, val_idx, mean, std)
            rec["val_macro_auprc"] = macro_auprc(y[val_idx], p)
            rec["val_auprc"] = [float(average_precision_score(y[val_idx][:, i], p[:, i])) for i in range(len(LABELS))]
            sched.step(rec["val_macro_auprc"])
            if rec["val_macro_auprc"] > state["best"]:
                state["best"] = rec["val_macro_auprc"]
                state["best_model"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_e = max(state["history"] + [rec], key=lambda r: r["val_macro_auprc"])["epoch"]
            state["done"] = e - best_e >= CFG["early_stopping"]["patience"]
        rec["seconds"] = round(time.time() - t0, 1)
        state["history"].append(rec)
        state["epoch"] = e
        state["done"] = state["done"] or e == max_epochs
        state.update(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict() if sched else None,
                     mean=mean, std=std)
        save_atomic(state, path)
        print(f"[{tag}] {json.dumps(rec)}", flush=True)
    if val_idx is not None:
        model.load_state_dict(state["best_model"])
    return model, mean, std, state["history"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--trial-epochs", type=int, default=1)
    args = ap.parse_args()
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    meta, x, y = load_data()
    fold, patient = meta["strat_fold"].to_numpy(), meta["patient_id"].to_numpy()
    print(f"{len(meta)} records, folds {sorted(set(fold))}, positives {y.sum(0).astype(int).tolist()}", flush=True)

    oof = np.full((len(meta), len(LABELS)), np.nan)
    histories, report = [], {"splits": []}
    for i, s in enumerate(CFG["splits"]):
        held = np.where(np.isin(fold, s["held_out"]))[0]
        val = np.where(fold == s["validation"])[0]
        tr = np.where(~np.isin(fold, s["held_out"] + [s["validation"]]))[0]
        parts = [set(patient[k]) for k in (tr, val, held)]
        assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2]), "patient in two parts"
        if args.trial:
            _, _, _, h = train("trial", x, y, tr, val, Path("checkpoints/resnet_trial"), args.trial_epochs)
            print("trial:", h, f"peak GPU {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")
            return
        model, mean, std, h = train(f"cv{i}", x, y, tr, val, Path("checkpoints/resnet"), CFG["early_stopping"]["max_epochs"])
        oof[held] = predict(model, x, held, mean, std)
        histories.append(h)
        report["splits"].append({**s, "n_train": len(tr), "n_val": len(val), "n_held_out": len(held), "history": h})
        LOG_JSON.write_text(json.dumps(report, indent=2))

    assert not np.isnan(oof).any()
    out = pd.DataFrame(oof, index=meta.index, columns=OUT_COLUMNS)
    out.insert(0, "strat_fold", fold)
    out.to_csv(OOF_CSV)

    best, epochs, lrs = final_schedule(histories)
    report["final"] = {"cv_best_epochs": best, "epochs": epochs, "lr_per_epoch": lrs}
    LOG_JSON.write_text(json.dumps(report, indent=2))
    print("final model:", report["final"], flush=True)
    _, _, _, h = train("final", x, y, np.arange(len(meta)), None, Path("checkpoints/resnet"), epochs, lrs)
    report["final"]["history"] = h
    LOG_JSON.write_text(json.dumps(report, indent=2))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()

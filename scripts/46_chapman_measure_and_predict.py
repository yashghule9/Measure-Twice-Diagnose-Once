"""Run the wave model, Ribeiro and ResNet on every Chapman record, applying
configs/chapman_exclusion_rules.yaml, with resumable checkpointing
(professor's fourth review, Part B, item 5: "give the expected run time...
save progress so it can resume"). Writes two files, flushed after every
CHUNK_SIZE records - NOT accumulated in memory and written once at the
end, so a kill/crash loses at most one in-progress chunk, not the whole
run:

  results/46_chapman_predictions.csv   - one row per INCLUDED record
  results/46_chapman_exclusions.csv    - one row per EXCLUDED record

On restart, both files are read first and every already-processed record
id (whichever file it ended up in) is skipped - the run picks up at the
next unprocessed record, never reprocessing or duplicating one that was
already written.

Ribeiro and ResNet inference are batched across each chunk, not called
per record: a profiling run found Keras's model.predict() costs ~20.5 s
per call when called one record at a time (batch_size=1) versus ~22 ms
per record when batched - a ~900x difference driven by per-call retracing
overhead, not actual compute. Calling it once per record would have made
the full run take days instead of hours. The wave model's measure_record()
takes one record's signal at a time by its own API and is left as a
per-record loop (it is not the bottleneck: ~337 ms/record).

This script measures and predicts only - it does not apply any G-lite
model, does not compare to labels, and computes no score. That is a
separate step, run only after this one completes and item 1-4's checks
pass (final_test_plan.md's "no threshold, weight or hyperparameter is
touched" discipline - no model is even loaded here beyond the three
already-frozen inference models themselves).
"""
from __future__ import annotations

import csv
import hashlib
import sys
import time
from pathlib import Path

WP5_SRC = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\src")
sys.path.insert(0, str(WP5_SRC))
sys.path.insert(0, ".")

import numpy as np
import torch
import yaml
from ecgenius.measure.pipeline import load_model, measure_record

from src.data.chapman_loader import (
    ChapmanRecordError, chapman_dir_default, list_record_ids, read_record, wave_model_input,
)
from src.neural.resnet1d import ResNet1d
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input

WAVE_CHECKPOINT = Path(r"C:\Users\physi\ecgenius-specialist-experts\ecgenius-wp5\results\resunet_ludb_best.pt")
RIBEIRO_MODEL_PATH = "data/raw/ribeiro_model_extracted/model/model.hdf5"
RESNET_CHECKPOINT = "checkpoints/resnet/final.pt"
EXCLUSION_RULES = yaml.safe_load(open("configs/chapman_exclusion_rules.yaml"))
MAX_PHYSICAL_MV = 20.0

PRED_CSV = Path("results/46_chapman_predictions.csv")
EXCL_CSV = Path("results/46_chapman_exclusions.csv")
CHUNK_SIZE = 200
PRED_FIELDS = ["record_id", "signal_sha256", "dx_codes", "n_beats", "rr_ms", "pr_ms", "qrs_ms", "qtc_bazett_ms",
               "ribeiro_1dAVb", "ribeiro_RBBB", "ribeiro_LBBB",
               "resnet_1dAVb", "resnet_RBBB", "resnet_LBBB"]
EXCL_FIELDS = ["record_id", "reason", "detail"]


def already_done(path: Path, key="record_id") -> set:
    if not path.exists():
        return set()
    with open(path, newline="") as f:
        return {row[key] for row in csv.DictReader(f)}


def check_exclusions(rec: dict) -> "tuple[str, str] | None":
    """Returns (reason, detail) if this record is excluded per
    configs/chapman_exclusion_rules.yaml, else None. read_record() already
    enforces unreadable_file and wrong_shape (it raises ChapmanRecordError,
    caught by the caller) - this only checks the two rules it cannot."""
    p = rec["p_signal"]
    if not np.isfinite(p).all():
        bad_leads = [rec["sig_name"][i] for i in range(p.shape[1]) if not np.isfinite(p[:, i]).all()]
        return "flat_or_invalid_lead", f"nan_or_inf in leads {bad_leads}"
    flat_leads = [rec["sig_name"][i] for i in range(p.shape[1]) if p[:, i].max() == p[:, i].min()]
    if flat_leads:
        return "flat_or_invalid_lead", f"flat (zero range) in leads {flat_leads}"
    if np.abs(p).max() > MAX_PHYSICAL_MV:
        return "flat_or_invalid_lead", f"out_of_range |value| > {MAX_PHYSICAL_MV} mV"
    return None


def main():
    chapman_dir = chapman_dir_default()
    record_ids = list_record_ids(chapman_dir)
    print(f"{len(record_ids)} records in {chapman_dir}")

    done = already_done(PRED_CSV) | already_done(EXCL_CSV)
    todo = [r for r in record_ids if r not in done]
    print(f"{len(done)} already processed (resuming), {len(todo)} left to do")

    if not todo:
        print("Nothing left to do.")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    wave_model = load_model(WAVE_CHECKPOINT, device=device)
    from tensorflow.keras.models import load_model as load_keras
    ribeiro_model = load_keras(RIBEIRO_MODEL_PATH, compile=False)
    resnet_state = torch.load(RESNET_CHECKPOINT, map_location=device, weights_only=False)
    resnet_model = ResNet1d(n_labels=3).to(device)
    key = "best_model" if resnet_state.get("best_model") is not None else "model"
    resnet_model.load_state_dict(resnet_state[key])
    resnet_model.eval()
    resnet_mean, resnet_std = resnet_state["mean"].to(device), resnet_state["std"].to(device)

    # Hashes of already-KEPT records' signals, rebuilt from the predictions
    # file on every start (not kept only in memory) so a resumed run still
    # catches a record that duplicates one processed in an earlier run.
    seen_signatures = set()
    if PRED_CSV.exists():
        with open(PRED_CSV, newline="") as f:
            for row in csv.DictReader(f):
                seen_signatures.add(row["signal_sha256"])

    PRED_CSV.parent.mkdir(parents=True, exist_ok=True)
    pred_is_new = not PRED_CSV.exists()
    excl_is_new = not EXCL_CSV.exists()
    pred_f = open(PRED_CSV, "a", newline="")
    excl_f = open(EXCL_CSV, "a", newline="")
    pred_w = csv.DictWriter(pred_f, fieldnames=PRED_FIELDS)
    excl_w = csv.DictWriter(excl_f, fieldnames=EXCL_FIELDS)
    if pred_is_new:
        pred_w.writeheader()
    if excl_is_new:
        excl_w.writeheader()

    t_start = time.time()
    n_done = 0
    for chunk_start in range(0, len(todo), CHUNK_SIZE):
        chunk = todo[chunk_start:chunk_start + CHUNK_SIZE]
        excl_rows = []
        kept = []  # list of dicts: record_id, signal_sha256, dx_codes, summary, rib_sig, res_x

        for record_id in chunk:
            try:
                rec = read_record(record_id, chapman_dir)
            except ChapmanRecordError as e:
                excl_rows.append({"record_id": record_id, "reason": "unreadable_file", "detail": str(e)})
                continue

            reason_detail = check_exclusions(rec)
            if reason_detail:
                excl_rows.append({"record_id": record_id, "reason": reason_detail[0], "detail": reason_detail[1]})
                continue

            sig_hash = hashlib.sha256(rec["p_signal"].tobytes()).hexdigest()
            if sig_hash in seen_signatures:
                excl_rows.append({"record_id": record_id, "reason": "exact_duplicate_signal",
                                   "detail": "duplicate of an earlier kept record (same signal hash)"})
                continue
            seen_signatures.add(sig_hash)

            p_signal, fs, lead_names_lower = wave_model_input(rec)
            summary, _ = measure_record(p_signal, fs=fs, lead_names=lead_names_lower, model=wave_model, device=device)

            kept.append({
                "record_id": record_id, "signal_sha256": sig_hash, "dx_codes": ",".join(rec["dx_codes"]),
                "summary": summary,
                "rib_sig": ptbxl_to_ribeiro_input(rec["p_signal"]).astype(np.float32),
                "res_x": (rec["p_signal"] * 1000.0).round().astype(np.int16).T,
            })

        if kept:
            rib_batch = np.stack([k["rib_sig"] for k in kept])
            rib_probs_batch = ribeiro_model.predict(rib_batch, batch_size=32, verbose=0)

            res_batch = np.stack([k["res_x"] for k in kept])
            with torch.no_grad():
                xb = (torch.from_numpy(res_batch).float().to(device) - resnet_mean) / resnet_std
                res_probs_batch = torch.sigmoid(resnet_model(xb)).cpu().numpy()

            for k, rib_probs, res_probs in zip(kept, rib_probs_batch, res_probs_batch):
                summary = k["summary"]
                pred_w.writerow({
                    "record_id": k["record_id"], "signal_sha256": k["signal_sha256"], "dx_codes": k["dx_codes"],
                    "n_beats": summary.get("n_beats"), "rr_ms": summary.get("rr_ms"),
                    "pr_ms": summary.get("pr_ms"), "qrs_ms": summary.get("qrs_ms"),
                    "qtc_bazett_ms": summary.get("qtc_bazett_ms"),
                    "ribeiro_1dAVb": rib_probs[0], "ribeiro_RBBB": rib_probs[1], "ribeiro_LBBB": rib_probs[2],
                    "resnet_1dAVb": res_probs[0], "resnet_RBBB": res_probs[1], "resnet_LBBB": res_probs[2],
                })
        for row in excl_rows:
            excl_w.writerow(row)
        pred_f.flush()
        excl_f.flush()

        n_done += len(chunk)
        elapsed = time.time() - t_start
        rate = n_done / elapsed
        eta = (len(todo) - n_done) / rate if rate else float("nan")
        print(f"  {n_done}/{len(todo)} done, {rate:.1f} rec/s, ETA {eta/60:.1f} min", flush=True)

    pred_f.close()
    excl_f.close()
    print(f"Done. {len(todo)} records processed this run in {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()

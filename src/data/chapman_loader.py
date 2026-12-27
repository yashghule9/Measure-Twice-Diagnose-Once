"""Chapman-Shaoxing/Ningbo file loading. Confirmed directly against real
downloaded files (`final_test_plan.md`'s Chapman section; `scripts/35_
chapman_file_read_test.py`'s 5-record test, repeated below against the
loader functions here) — nothing here is guessed.

Confirmed layout (data/raw/chapman, copied read-only from
`ECGenius-Ontology-CDSS/data/raw/physionet_test_set` and
`ECGenius-Ontology-CDSS/condition_names_snomed.csv`, Phase 0's inventory):
  - `records/*.hea` + `records/*.mat`: 4,447 WFDB records, fs=500, 12
    leads, 5000 samples (10 s), units mV, gain 1000/mV baseline 0 (same
    convention as PTB-XL's own `.dat` files, so the same divide-by-1000
    unit conversion applies — no new conversion). Lead order
    I,II,III,aVR,aVL,aVF,V1-V6 — identical to PTB-XL's own order (case
    aside), so no lead reordering is needed.
  - Each `.hea`'s trailing comment lines carry `#Age`, `#Sex`, `#Dx`
    (comma-separated SNOMED-CT codes), `#Rx`, `#Hx`, `#Sx`. No separate
    patient-ID field (see final_test_plan.md's bootstrap-without-patient-
    IDs note).
  - `condition_names_snomed.csv`: Acronym Name, Full Name, Snomed_CT —
    used only to cross-check `#Dx` codes against this project's label
    mapping (1AVB/CRBBB-via-RBBB/CLBBB-via-LBBB), never as a model input.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import wfdb

# Same order as PTB-XL's PTBXL_LEAD_ORDER (src/data/ptbxl_loader.py), case
# aside — confirmed against a real downloaded header.
CHAPMAN_LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
EXPECTED_FS = 500.0
EXPECTED_SIG_LEN = 5000
EXPECTED_N_SIG = 12


class ChapmanRecordError(Exception):
    """Raised when a record's file does not match the confirmed layout above."""


def chapman_dir_default() -> Path:
    """The full 45,152-record PhysioNet ecg-arrhythmia 1.0.0 set (professor's
    fourth review, 2026-12-27: "Not GO on the 4,447-record set... the
    subset's selection cannot be verified and it may have few positives").
    The earlier 4,447-record subset, kept only for the item-1 label-count
    comparison, lives separately at data/raw/chapman (not used by default
    any more - pass it explicitly if that specific comparison is needed)."""
    return Path("data/raw/chapman_full")


_INDEX_CACHE: dict = {}


def _record_index(chapman_dir: Path) -> dict:
    """record_id -> its real .hea path. Built once per directory and
    cached: supports both the flat `records/*.hea` convention (the old
    4,447-record subset copy) and the real PhysioNet release's nested
    `WFDBRecords/<xx>/<yyy>/*.hea` layout, without the caller needing to
    know which one it is looking at."""
    key = str(chapman_dir)
    if key not in _INDEX_CACHE:
        flat_dir = chapman_dir / "records"
        if flat_dir.is_dir():
            idx = {p.stem: p for p in flat_dir.glob("*.hea")}
        else:
            idx = {p.stem: p for p in chapman_dir.glob("WFDBRecords/**/*.hea")}
        _INDEX_CACHE[key] = idx
    return _INDEX_CACHE[key]


def list_record_ids(chapman_dir: "str | Path" = None) -> list[str]:
    chapman_dir = Path(chapman_dir) if chapman_dir else chapman_dir_default()
    return sorted(_record_index(chapman_dir).keys())


def load_condition_names(chapman_dir: "str | Path" = None) -> pd.DataFrame:
    """Acronym -> {Full Name, Snomed_CT (as string - codes are long
    integers, kept as strings throughout this loader to avoid any float
    round-tripping)."""
    chapman_dir = Path(chapman_dir) if chapman_dir else chapman_dir_default()
    # The official release names this ConditionNames_SNOMED-CT.csv; the
    # earlier 4,447-record subset copy (made before the full release was
    # fetched) was saved as condition_names_snomed.csv - support both.
    for fname in ("ConditionNames_SNOMED-CT.csv", "condition_names_snomed.csv"):
        candidate = chapman_dir / fname
        if candidate.exists():
            break
    else:
        raise ChapmanRecordError(f"no condition-names file found under {chapman_dir}")
    df = pd.read_csv(candidate, dtype=str)
    df = df.rename(columns={"Acronym Name": "acronym"}).set_index("acronym")
    return df


def read_record(record_id: str, chapman_dir: "str | Path" = None) -> dict:
    """Reads one record's signal + header fields. Raises ChapmanRecordError
    if it doesn't match the confirmed layout - callers should treat that as
    an unreadable file (final_test_plan.md's record-exclusion policy is
    "none needed", so an unreadable file is a loader bug or a corrupt file
    to report, not a record to silently skip)."""
    chapman_dir = Path(chapman_dir) if chapman_dir else chapman_dir_default()
    idx = _record_index(chapman_dir)
    if record_id not in idx:
        raise ChapmanRecordError(f"{record_id}: not found under {chapman_dir}")
    path = str(idx[record_id].with_suffix(""))
    try:
        rec = wfdb.rdrecord(path)
    except Exception as e:  # noqa: BLE001 - surfaced as ChapmanRecordError, not swallowed
        raise ChapmanRecordError(f"{record_id}: could not read WFDB record: {type(e).__name__}: {e}") from e

    if rec.fs != EXPECTED_FS:
        raise ChapmanRecordError(f"{record_id}: fs={rec.fs}, expected {EXPECTED_FS}")
    if rec.sig_len != EXPECTED_SIG_LEN:
        raise ChapmanRecordError(f"{record_id}: sig_len={rec.sig_len}, expected {EXPECTED_SIG_LEN}")
    if rec.n_sig != EXPECTED_N_SIG:
        raise ChapmanRecordError(f"{record_id}: n_sig={rec.n_sig}, expected {EXPECTED_N_SIG}")
    sig_names_upper = [s.upper() for s in rec.sig_name]
    if sig_names_upper != CHAPMAN_LEAD_ORDER:
        raise ChapmanRecordError(f"{record_id}: lead order {rec.sig_name} does not match {CHAPMAN_LEAD_ORDER}")
    if not all(u == "mV" for u in rec.units):
        raise ChapmanRecordError(f"{record_id}: units are not all mV: {rec.units}")
    if not (all(g == 1000.0 for g in rec.adc_gain) and all(b == 0 for b in rec.baseline)):
        raise ChapmanRecordError(f"{record_id}: unexpected gain/baseline convention: "
                                  f"gain={rec.adc_gain}, baseline={rec.baseline}")
    if rec.p_signal.shape != (EXPECTED_SIG_LEN, EXPECTED_N_SIG):
        raise ChapmanRecordError(f"{record_id}: p_signal shape {rec.p_signal.shape}, expected "
                                  f"({EXPECTED_SIG_LEN}, {EXPECTED_N_SIG})")

    comments = {}
    for line in rec.comments:
        if ":" in line:
            key, _, val = line.partition(":")
            comments[key.strip()] = val.strip()

    dx_field = comments.get("Dx", "")
    dx_codes = [c.strip() for c in dx_field.split(",") if c.strip()] if dx_field else []

    return {
        "ecg_id": record_id,
        "fs": rec.fs,
        "sig_len": rec.sig_len,
        "n_sig": rec.n_sig,
        "sig_name": rec.sig_name,
        "p_signal": rec.p_signal,
        "age": comments.get("Age"),
        "sex": comments.get("Sex"),
        "dx_codes": dx_codes,
    }


def wave_model_input(rec: dict) -> tuple:
    """(p_signal, fs, lead_names_lower) in the exact form `measure_record`
    (ecgenius-wp5) expects - same call convention as scripts/03a/32/33/34's
    own wave-model invocations: no resampling (fs already matches the wave
    model's TRAINED_FS=500), no reordering (lead order already matches),
    only the same lowercase-name mapping the wave model already does
    elsewhere in this project."""
    return rec["p_signal"], rec["fs"], [s.lower() for s in rec["sig_name"]]

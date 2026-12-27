"""PTB-XL metadata loading. Column names and formats verified directly against
the downloaded `ptbxl_database.csv` / `scp_statements.csv` (build plan task 2.2) —
nothing here is guessed.

Confirmed layout (data/raw/ptbxl, PTB-XL 1.0.3):
  - `ptbxl_database.csv`, index `ecg_id`, 21799 rows, 27 columns including
    `scp_codes` (a stringified dict of code -> likelihood 0-100),
    `strat_fold` (1-10, patient-wise), `filename_lr`/`filename_hr`
    (paths to the 100 Hz / 500 Hz wfdb records).
  - `records500/.../..._hr` records: fs=500, 12 leads, 5000 samples (10 s),
    units mV, lead names ['I','II','III','AVR','AVL','AVF','V1'..'V6'].
  - Pilot SCP codes confirmed present in `scp_statements.csv`: NORM, 1AVB,
    CLBBB, CRBBB (diagnostic), AFIB (rhythm).
"""

from __future__ import annotations

import ast
from pathlib import Path

import pandas as pd

# Standard PTB-XL wfdb lead order, as read from a sample header.
PTBXL_LEAD_ORDER = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def load_metadata(ptbxl_dir: "str | Path") -> pd.DataFrame:
    """Load ptbxl_database.csv with scp_codes parsed into real dicts."""
    ptbxl_dir = Path(ptbxl_dir)
    df = pd.read_csv(ptbxl_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)
    return df


def load_scp_statements(ptbxl_dir: "str | Path") -> pd.DataFrame:
    return pd.read_csv(Path(ptbxl_dir) / "scp_statements.csv", index_col=0)


def positive_label(df: pd.DataFrame, code: str, min_likelihood: float = 0.0) -> pd.Series:
    """True where `code` is present in a record's scp_codes with likelihood
    >= min_likelihood. Per the build plan (task 2.4): likelihood 0 still
    counts as present (the code was recorded, just with 0 confidence) — the
    label is "code present at all" by default, not "likelihood > 0". Pass
    min_likelihood=50.0 for the side-check variant.
    """
    return df["scp_codes"].apply(
        lambda codes: code in codes and codes[code] >= min_likelihood
    )

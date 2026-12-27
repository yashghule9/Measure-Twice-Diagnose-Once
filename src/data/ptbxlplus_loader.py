"""PTB-XL+ measurement loading. Column names verified directly against the
downloaded `features/feature_description.csv` and the real CSV headers (build
plan task 2.2) — nothing here is guessed.

Confirmed layout (data/raw/ptbxlplus/features):
  - `12sl_features.csv`, `unig_features.csv`, `ecgdeli_features.csv`, each
    keyed by `ecg_id` (same id space as PTB-XL's `ptbxl_database.csv`).
  - 12SL and Uni-G both already use the canonical "Global" column names from
    `feature_description.csv`'s `id` field directly as headers, e.g.
    `PR_Int_Global`, `QRS_Dur_Global`, `QT_Int_Global`, `QT_IntBazett_Global`,
    `QT_IntFridericia_Global`, `RR_Mean_Global`, `HR__Global`. ECGDeli uses its
    own naming (`PQ_Int_X` per lead, no Global PR/QRS/QT columns the same way)
    and is kept only as a later robustness-check source (build plan task 2.6).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

# The "Global" measurement columns this project uses, confirmed present in
# both 12sl_features.csv and unig_features.csv with identical names.
CORE_GLOBAL_COLUMNS = [
    "PR_Int_Global",
    "QRS_Dur_Global",
    "QT_Int_Global",
    "QT_IntBazett_Global",
    "QT_IntFridericia_Global",
    "RR_Mean_Global",
    "HR__Global",
]


def load_source(ptbxlplus_dir: "str | Path", source: str) -> pd.DataFrame:
    """source: '12sl', 'unig', or 'ecgdeli'."""
    path = Path(ptbxlplus_dir) / "features" / f"{source}_features.csv"
    df = pd.read_csv(path, index_col="ecg_id")
    return df


def core_measurements(ptbxlplus_dir: "str | Path", source: str) -> pd.DataFrame:
    df = load_source(ptbxlplus_dir, source)
    cols = [c for c in CORE_GLOBAL_COLUMNS if c in df.columns]
    return df[cols]

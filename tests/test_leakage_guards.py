"""Automated checks for build-plan task 2.7: no patient in two folds, fold 10
locked (see test_fold_lock.py), no banned columns reach the rules.
"""

from pathlib import Path

import pytest

from src.data.ptbxl_loader import load_metadata
from src.data.banned import BANNED_METADATA_COLUMNS
from src.data.ptbxlplus_loader import CORE_GLOBAL_COLUMNS

PTBXL_DIR = Path("data/raw/ptbxl")


@pytest.mark.skipif(not PTBXL_DIR.exists(), reason="PTB-XL not downloaded")
def test_no_patient_in_two_folds():
    meta = load_metadata(PTBXL_DIR)
    folds_per_patient = meta.groupby("patient_id")["strat_fold"].nunique()
    assert (folds_per_patient > 1).sum() == 0


def test_core_measurement_columns_exclude_banned_metadata():
    assert BANNED_METADATA_COLUMNS.isdisjoint(CORE_GLOBAL_COLUMNS)


def test_core_measurement_columns_are_measurement_only():
    # Every core column name should look like a measurement (contains one of
    # these clinical-measurement substrings), not a label/report field.
    measurement_markers = ("PR_", "QRS_", "QT_", "RR_", "HR_")
    for col in CORE_GLOBAL_COLUMNS:
        assert any(col.startswith(m) for m in measurement_markers), col

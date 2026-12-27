"""Fold access control. Fold 10 is the final, locked test set (build plan,
Section 1: "Keep fold 10 locked ... raise an error if fold 10 is requested
before Phase 7").

Fold 9 was locked separately on 2026-12-26 (Parth's gate-freeze decision,
PAPER_NOTES.md): after that date, folds 9 and 10 together are the final
test for Phase 4's rule-learning work, scored once. Before that date, fold
9 was used as an open pilot/go-no-go fold (e.g. the Ribeiro-model
predictions already computed in results/10_ribeiro_predictions_folds1to9.csv,
saved but never scored) - this lock does not retroactively invalidate that,
it only prevents further reads of fold 9 going forward.

PTB-XL's own patient-wise fold assignment is the `strat_fold` column (1-10)
in `ptbxl_database.csv`. We reuse it as-is rather than re-splitting.
"""

from __future__ import annotations

import pandas as pd

LOCKED_FOLD = 10
FOLD9_LOCKED_SINCE = "2026-12-26"
TRAIN_FOLDS = tuple(range(1, 9))   # 1-8: train neural model, learn rules, fit combiner, go/no-go CV
PILOT_FOLD = (9,)                  # fold 9: locked since 2026-12-26 - part of the final test now
ALL_UNLOCKED_FOLDS = TRAIN_FOLDS + PILOT_FOLD  # 1-9 - name kept for history; fold 9 is gated too now
FINAL_TEST_FOLDS = PILOT_FOLD + (LOCKED_FOLD,)  # (9, 10): the frozen final test, scored once


class Fold10LockedError(RuntimeError):
    pass


class Fold9LockedError(RuntimeError):
    pass


def filter_folds(
    df: pd.DataFrame,
    folds: "tuple[int, ...] | list[int]",
    fold_column: str = "strat_fold",
    allow_fold10: bool = False,
    allow_fold9: bool = False,
) -> pd.DataFrame:
    """Return rows whose `fold_column` is in `folds`.

    Raises Fold10LockedError if fold 10 is requested without allow_fold10=True,
    and Fold9LockedError if fold 9 is requested without allow_fold9=True
    (locked since FOLD9_LOCKED_SINCE). Neither flag flips automatically from
    a phase check - passing it is a deliberate, visible act a human/script
    must take for the one call that is really the frozen final-test scoring.
    """
    if LOCKED_FOLD in folds and not allow_fold10:
        raise Fold10LockedError(
            f"Fold {LOCKED_FOLD} is locked until Phase 7. "
            "Pass allow_fold10=True explicitly if this call is really Phase 7."
        )
    if 9 in folds and not allow_fold9:
        raise Fold9LockedError(
            f"Fold 9 has been locked since {FOLD9_LOCKED_SINCE} (gate freeze, "
            "PAPER_NOTES.md). It is part of the final test now, scored once "
            "alongside fold 10. Pass allow_fold9=True explicitly if this call "
            "is really that final scoring."
        )
    return df[df[fold_column].isin(folds)].copy()

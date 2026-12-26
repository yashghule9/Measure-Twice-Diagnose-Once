import pandas as pd
import pytest

from src.data.folds import filter_folds, Fold10LockedError, Fold9LockedError, TRAIN_FOLDS


def _dummy_df():
    return pd.DataFrame({"ecg_id": range(1, 11), "strat_fold": range(1, 11)})


def test_fold10_raises_by_default():
    df = _dummy_df()
    with pytest.raises(Fold10LockedError):
        filter_folds(df, folds=list(range(1, 11)))


def test_fold10_raises_even_alone():
    df = _dummy_df()
    with pytest.raises(Fold10LockedError):
        filter_folds(df, folds=[10])


def test_fold9_raises_by_default():
    df = _dummy_df()
    with pytest.raises(Fold9LockedError):
        filter_folds(df, folds=[9])


def test_folds_1_to_8_work_without_any_flag():
    df = _dummy_df()
    out = filter_folds(df, folds=list(TRAIN_FOLDS))
    assert set(out["strat_fold"]) == set(range(1, 9))


def test_fold10_allowed_when_explicit():
    df = _dummy_df()
    out = filter_folds(df, folds=[10], allow_fold10=True)
    assert set(out["strat_fold"]) == {10}


def test_fold9_allowed_when_explicit():
    df = _dummy_df()
    out = filter_folds(df, folds=[9], allow_fold9=True)
    assert set(out["strat_fold"]) == {9}


def test_fold9_and_10_together_need_both_flags():
    df = _dummy_df()
    with pytest.raises(Fold9LockedError):
        filter_folds(df, folds=[9, 10], allow_fold10=True)
    with pytest.raises(Fold10LockedError):
        filter_folds(df, folds=[9, 10], allow_fold9=True)
    out = filter_folds(df, folds=[9, 10], allow_fold9=True, allow_fold10=True)
    assert set(out["strat_fold"]) == {9, 10}

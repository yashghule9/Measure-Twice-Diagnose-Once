import numpy as np
import pytest

from src.neural.ribeiro_convert import (
    ptbxl_to_ribeiro_input,
    PTBXL_LEAD_ORDER,
    RIBEIRO_LEAD_ORDER,
    RIBEIRO_PAD_SAMPLES,
    RIBEIRO_SCALE_FACTOR,
)


def _fake_record():
    # Each lead is a distinct constant value = its PTB-XL index, so a wrong
    # lead-reorder permutation shows up immediately as a wrong constant.
    sig = np.zeros((5000, 12), dtype=np.float64)
    for i in range(12):
        sig[:, i] = float(i)
    return sig


def test_output_shape():
    out = ptbxl_to_ribeiro_input(_fake_record())
    assert out.shape == (4096, 12)


def test_padding_is_zero_at_both_ends():
    out = ptbxl_to_ribeiro_input(_fake_record())
    assert np.all(out[:RIBEIRO_PAD_SAMPLES] == 0.0)
    assert np.all(out[-RIBEIRO_PAD_SAMPLES:] == 0.0)
    # middle region should be nonzero (constant leads scaled, except lead 0 which is literally 0)
    middle = out[RIBEIRO_PAD_SAMPLES:-RIBEIRO_PAD_SAMPLES]
    assert middle.shape[0] == 4000


_RIBEIRO_TO_PTBXL_NAME = {"DI": "I", "DII": "II", "DIII": "III", "AVL": "AVL",
                           "AVF": "AVF", "AVR": "AVR", "V1": "V1", "V2": "V2",
                           "V3": "V3", "V4": "V4", "V5": "V5", "V6": "V6"}


def test_lead_reorder_matches_names():
    out = ptbxl_to_ribeiro_input(_fake_record())
    middle = out[RIBEIRO_PAD_SAMPLES + 2000]
    for ribeiro_pos, ribeiro_name in enumerate(RIBEIRO_LEAD_ORDER):
        ptbxl_pos = PTBXL_LEAD_ORDER.index(_RIBEIRO_TO_PTBXL_NAME[ribeiro_name])
        expected = ptbxl_pos * RIBEIRO_SCALE_FACTOR
        assert middle[ribeiro_pos] == pytest.approx(expected, rel=0.01, abs=0.05)


def test_scale_factor_applied():
    sig = np.ones((5000, 12), dtype=np.float64)
    out = ptbxl_to_ribeiro_input(sig)
    middle = out[RIBEIRO_PAD_SAMPLES + 2000]
    assert np.allclose(middle, RIBEIRO_SCALE_FACTOR, atol=1e-3)


def test_wrong_shape_rejected():
    with pytest.raises(ValueError):
        ptbxl_to_ribeiro_input(np.zeros((4999, 12)))

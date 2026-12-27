"""Cache folds 1-8 PTB-XL signals as one int16 array (raw ADC units, 1000/mV).

Folds 9/10 are never read: records come only from filter_folds(TRAIN_FOLDS).
Every header is checked (500 Hz, 12 leads, PTB-XL lead order, gain 1000,
baseline 0) so the integers can be used without a per-record conversion.
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import wfdb

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.folds import TRAIN_FOLDS, filter_folds
from src.data.ptbxl_loader import PTBXL_LEAD_ORDER, load_metadata

PTBXL_DIR = Path("data/raw/ptbxl")
CACHE = Path("data/cache/ptbxl_folds1to8_int16.npy")   # (n, 12, 5000)
IDS = Path("data/cache/ptbxl_folds1to8_ecg_ids.npy")


def main():
    meta = filter_folds(load_metadata(PTBXL_DIR), TRAIN_FOLDS)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    tmp = CACHE.with_suffix(".tmp.npy")
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.int16, shape=(len(meta), 12, 5000))

    def load(item):
        i, name = item
        path = str(PTBXL_DIR / name)
        h = wfdb.rdheader(path)
        assert h.fs == 500 and h.sig_len == 5000, path
        assert [s.upper() for s in h.sig_name] == PTBXL_LEAD_ORDER, path
        assert set(h.fmt) == {"16"} and set(h.adc_gain) == {1000.0} and set(h.baseline) == {0}, path
        x = np.fromfile(path + ".dat", dtype="<i2").reshape(5000, 12)
        assert not (x == -32768).any(), f"missing-sample marker in {path}"
        out[i] = x.T

    with ThreadPoolExecutor(16) as ex:
        for n, _ in enumerate(ex.map(load, enumerate(meta["filename_hr"])), 1):
            if n % 2000 == 0:
                print(f"{n}/{len(meta)}", flush=True)
    out.flush()
    del out
    np.save(IDS, meta.index.to_numpy())
    tmp.replace(CACHE)
    print("wrote", CACHE, len(meta))


if __name__ == "__main__":
    main()

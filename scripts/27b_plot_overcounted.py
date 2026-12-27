"""Step 2 of task 3: plot lead II with beat markers, from the .npy files
step 1 saved. No torch/wfdb/scipy import here - matplotlib and numpy only,
to keep this process light while it runs alongside GPU training."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SIG_DIR = Path("results/27_overcounted_signals")
OUT_DIR = Path("results/27_overcounted_plots")
OUT_DIR.mkdir(exist_ok=True)

detail = pd.read_csv("results/27_overcounted_beat_detail.csv", index_col="ecg_id")

for ecg_id in detail.index:
    physical = np.load(SIG_DIR / f"ecg_{ecg_id}_signal.npy")
    peaks = np.load(SIG_DIR / f"ecg_{ecg_id}_peaks.npy")
    n_beats = detail.loc[ecg_id, "n_beats_recomputed"]

    fig, ax = plt.subplots(figsize=(14, 3))
    t = np.arange(len(physical)) / 500.0
    ax.plot(t, physical, lw=0.8, color="black")
    for p in peaks:
        ax.axvline(p / 500.0, color="red", lw=0.8, alpha=0.6)
    ax.set_title(f"ecg_id={ecg_id}  n_beats={n_beats}  lead II  (red = detected QRS peak)")
    ax.set_xlabel("seconds")
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"ecg_{ecg_id}.png", dpi=110)
    plt.close(fig)
    print(f"wrote {OUT_DIR / f'ecg_{ecg_id}.png'}")

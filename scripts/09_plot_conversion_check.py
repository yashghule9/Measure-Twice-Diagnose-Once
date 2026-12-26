"""Plot 5 PTB-XL records (folds 1-8) beside their Ribeiro-model-ready
converted form, for a visual sanity check before the full folds 1-9 run."""
import sys
import numpy as np
import matplotlib.pyplot as plt
import wfdb

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata
from src.data.folds import filter_folds, TRAIN_FOLDS
from src.neural.ribeiro_convert import ptbxl_to_ribeiro_input, RIBEIRO_LEAD_ORDER

PTBXL_DIR = "data/raw/ptbxl"
PLOT_LEADS = ["II", "V2"]  # one limb, one precordial
RIBEIRO_PLOT_IDX = {name: RIBEIRO_LEAD_ORDER.index("D" + name if name in ("II",) else name)
                     for name in PLOT_LEADS}
# "II" in Ribeiro order is "DII"; V2 stays "V2"
RIBEIRO_PLOT_IDX = {"II": RIBEIRO_LEAD_ORDER.index("DII"), "V2": RIBEIRO_LEAD_ORDER.index("V2")}


def main():
    meta = load_metadata(PTBXL_DIR)
    meta18 = filter_folds(meta, folds=list(TRAIN_FOLDS))
    sample = meta18.sample(n=5, random_state=42)

    fig, axes = plt.subplots(5, 4, figsize=(16, 12))
    for row, (ecg_id, rec_row) in enumerate(sample.iterrows()):
        rec = wfdb.rdrecord(f"{PTBXL_DIR}/{rec_row['filename_hr']}")
        sig_mv = rec.p_signal  # (5000, 12) mV, 500 Hz
        converted = ptbxl_to_ribeiro_input(sig_mv)  # (4096, 12), model scale, 400 Hz

        for col, lead in enumerate(PLOT_LEADS):
            ptbxl_idx = rec.sig_name.index(lead)
            t_orig = np.arange(5000) / 500.0
            axes[row, col * 2].plot(t_orig, sig_mv[:, ptbxl_idx], linewidth=0.6)
            axes[row, col * 2].set_title(f"ecg_id={ecg_id} PTB-XL {lead} (mV, 500Hz)", fontsize=8)

            t_conv = np.arange(4096) / 400.0
            axes[row, col * 2 + 1].plot(t_conv, converted[:, RIBEIRO_PLOT_IDX[lead]], linewidth=0.6, color="darkorange")
            axes[row, col * 2 + 1].set_title(f"converted (x2.05, 400Hz, padded)", fontsize=8)

    plt.tight_layout()
    out_path = "results/06_conversion_check_plot.png"
    plt.savefig(out_path, dpi=120)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()

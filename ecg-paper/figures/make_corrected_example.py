"""Figure 3: two real, logged decisions on development data (folds 1-8;
never fold 9/10 or Chapman), from results/31_final_test_score_rehearsal_f1to6.json's
examples_g_vs_a0 list (frozen-artifact rehearsal fit folds 1-6, scored
folds 7-8 -- both squarely inside development).

Fixed: ecg_id 18930, classifier ribeiro, diagnosis 1AVB, kind "fixed":
true_label=1, A0_pred=0 (missed), G_pred=1 (caught). PR_Int_Global=254ms
(Uni-G's own value for this record, read from the json, not re-derived).

Broken: ecg_id 1156, classifier ribeiro, diagnosis 1AVB, kind "broken":
true_label=0, A0_pred=0 (correct), G_pred=1 (new false alarm).
PR_Int_Global=186ms, QRS_Dur_Global=146ms (same source).

On-trace brackets mark one representative beat's approximate onset span for
illustration only; found by a simple onset search on the real raw signal,
not by Uni-G's own (undisclosed) algorithm -- the caption says so.

Run from ecg-paper/figures/. Reads PTB-XL raw signal (read-only) from the
experiment repo; writes only into this directory.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import wfdb
from scipy.signal import find_peaks

REPO = Path("../..")  # ecg-paper now lives inside Measure-Twice-Diagnose-Once itself
LEAD = "II"

rec_json = json.loads((REPO / "results/31_final_test_score_rehearsal_f1to6.json").read_text())


def find_entry(ecg_id, kind):
    return next(e for e in rec_json["examples_g_vs_a0"]
                if e["classifier"] == "ribeiro" and e["diagnosis"] == "1AVB"
                and e["kind"] == kind and e["ecg_id"] == ecg_id)


def load_signal(ecg_id, folder):
    rec = wfdb.rdrecord(str(REPO / f"data/raw/ptbxl/records500/{folder}/{ecg_id:05d}_hr"))
    fs = rec.fs
    sig = rec.p_signal[:, rec.sig_name.index(LEAD)]
    return sig, fs


def onset_search(sig, fs, pr_ms):
    smoothed = np.convolve(sig, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(smoothed, height=0.6 * np.percentile(smoothed, 99),
                           distance=int(0.35 * fs))
    r_peak = peaks[len(peaks) // 2]
    deriv = np.gradient(smoothed)
    search = range(r_peak - int(0.08 * fs), r_peak)
    qrs_onset = r_peak - int(0.04 * fs)
    for i in reversed(search):
        if abs(deriv[i]) < 0.02 * np.max(np.abs(deriv[r_peak - int(0.06 * fs):r_peak])):
            qrs_onset = i
            break
    pr_samples = int(pr_ms / 1000.0 * fs)
    p_onset = qrs_onset - pr_samples
    return p_onset, qrs_onset, r_peak


def panel(ax, ecg_id, folder, pr_ms, label, color):
    sig, fs = load_signal(ecg_id, folder)
    t = np.arange(len(sig)) / fs
    p_onset, qrs_onset, r_peak = onset_search(sig, fs, pr_ms)
    win_lo = max(0, p_onset - int(0.3 * fs))
    win_hi = min(len(sig), r_peak + int(0.5 * fs))
    ax.plot(t[win_lo:win_hi], sig[win_lo:win_hi], color="black", linewidth=0.9)
    y0, y1 = ax.get_ylim()
    bracket_y = y0 + 0.1 * (y1 - y0)
    ax.annotate("", xy=(t[qrs_onset], bracket_y), xytext=(t[p_onset], bracket_y),
                arrowprops=dict(arrowstyle="<->", color=color, linewidth=1.1))
    ax.text((t[p_onset] + t[qrs_onset]) / 2, bracket_y + 0.08 * (y1 - y0),
            f"PR {pr_ms:.0f} ms", ha="center", va="bottom", fontsize=11, color=color)
    ax.axvline(t[p_onset], color="gray", linewidth=0.5, linestyle=":")
    ax.axvline(t[qrs_onset], color="gray", linewidth=0.5, linestyle=":")
    ax.set_title(label, fontsize=10.5, loc="left")
    ax.set_ylabel(f"Lead {LEAD} (mV)", fontsize=10.5)
    ax.set_xlim(t[win_lo], t[win_hi])
    ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.12 * (y1 - y0))
    ax.tick_params(labelsize=9.5)
    return qrs_onset, r_peak, t, fs


fixed = find_entry(18930, "fixed")
assert fixed["true_label"] == 1 and fixed["A0_pred"] == 0 and fixed["G_pred"] == 1
broken = find_entry(1156, "broken")
assert broken["true_label"] == 0 and broken["A0_pred"] == 0 and broken["G_pred"] == 1

fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.8))

panel(axes[0], 18930, "18000", fixed["measurements"]["PR_Int_Global"],
      "Fixed: record 18930, true 1AVB, missed by Neural-only, caught by "
      "Measurements", "tab:green")

qrs_onset, r_peak, t, fs = panel(axes[1], 1156, "01000", broken["measurements"]["PR_Int_Global"],
      "Broken: record 1156, true negative, correct by Neural-only, "
      "false alarm by Measurements", "tab:red")
qrs_ms = broken["measurements"]["QRS_Dur_Global"]
y0b, y1b = axes[1].get_ylim()
axes[1].annotate(f"QRS {qrs_ms:.0f} ms", xy=(t[r_peak] + 0.22, y1b - 0.08 * (y1b - y0b)),
                  fontsize=11, color="tab:red", ha="left", va="top",
                  bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

axes[1].set_xlabel("Time (s)", fontsize=9.5)
fig.tight_layout()
fig.savefig("corrected_example.pdf")
print("wrote corrected_example.pdf (fixed: 18930, broken: 1156)")

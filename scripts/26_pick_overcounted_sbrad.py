"""Pick 10 SBRAD records with wave-model n_beats in [11,19], spread across
that range (not just the most common bucket), for task 3's plots."""
import sys
import pandas as pd

sys.path.insert(0, ".")
from src.data.ptbxl_loader import load_metadata, positive_label
from src.data.folds import filter_folds, TRAIN_FOLDS

meta = filter_folds(load_metadata("data/raw/ptbxl"), list(TRAIN_FOLDS))
wave = pd.read_csv("results/03_wave_model_predictions_folds1to8.csv", index_col="ecg_id").reindex(meta.index)
sbrad = positive_label(meta, "SBRAD", min_likelihood=0.0)

mask = sbrad & wave["n_beats"].between(11, 19)
cand = wave.loc[mask, ["n_beats"]].join(meta.loc[mask, ["filename_hr"]])
cand = cand.sort_values("n_beats")
print(f"{len(cand)} candidates")

picked = []
for nb, grp in cand.groupby("n_beats"):
    picked.append(grp.index[0])
picked = picked[:10] if len(picked) >= 10 else picked
remaining = [i for i in cand.index if i not in picked]
while len(picked) < 10 and remaining:
    picked.append(remaining.pop(0))

out = cand.loc[picked].sort_values("n_beats")
print(out)
out.to_csv("results/26_picked_sbrad_overcounted.csv")

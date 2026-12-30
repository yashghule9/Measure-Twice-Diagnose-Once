"""Generates figures/net_gain.pdf and figures/pipeline.pdf for the paper.
Numbers here must match numbers.tex exactly. Run once; committed PDFs are
vector and legible in black and white.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.family"] = "serif"
plt.rcParams["pdf.fonttype"] = 42

# ---------------------------------------------------------------------
# Figure 2: pooled NET per 1,000 ECGs vs. Neural-only, Measurements and
# Meas-3 shown as separate series, both classifiers, across development,
# final test and Chapman. Measurements was never run on Chapman (point 5),
# so those two bars are simply absent there, not zero.
# Every rate = committed pooled NET point/CI from numbers.tex x1000 / N,
# the same linear transform already used for the existing per-1,000 rates.
# N: dev=17,418 (\NFoldsOneToEight); final test=4,381 (\NFoldsNineTen);
# Chapman=43,366 (\NChapmanIncluded).
# Dev Measurements: \DevPooledNetG=150[103,196] (Ribeiro), \DevPooledNetGResnet=53[21,85].
# Dev Meas-3: \GliteSameToolNetRibeiro=79[41,119], \GliteSameToolNetResnet=0[-26,28].
# Final Measurements: \FinalRibeiroGNet=25[5,47], \FinalPooledNetGResnet=33[14,52].
# Final Meas-3: \FinalPooledNetGliteRibeiro=25[6,43], \FinalPooledNetGliteResnet=23[5,41].
# Chapman Meas-3: \ChapmanRibeiroGliteNet=-136[-190,-83], \ChapmanResnetGliteNet=205[152,258].
# ---------------------------------------------------------------------
stages = ["Development\n(folds 1-8)\nN=17,418", "Final test\n(folds 9+10)\nN=4,381",
          "Chapman\n(external)\nN=43,366"]


def rate(net, lo, hi, n):
    return net * 1000 / n, lo * 1000 / n, hi * 1000 / n


N = [17418, 4381, 43366]
# series[name] = (color, hatch, [(net,lo,hi) or None for each of 3 stages])
series = {
    "Measurements, Ribeiro": ("0.85", "", [(150, 103, 196), (25, 5, 47), None]),
    "Measurements, ResNet":  ("0.4", "",   [(53, 21, 85), (33, 14, 52), None]),
    "Meas-3, Ribeiro":       ("0.85", "//", [(79, 41, 119), (25, 6, 43), (-136, -190, -83)]),
    "Meas-3, ResNet":        ("0.4", "//",  [(0, -26, 28), (23, 5, 41), (205, 152, 258)]),
}

x = np.arange(len(stages))
n_series = len(series)
w = 0.8 / n_series

fig, ax = plt.subplots(figsize=(3.6, 2.9))
for i, (label, (color, hatch, vals)) in enumerate(series.items()):
    offset = (i - (n_series - 1) / 2) * w
    heights, lo_err, hi_err, present = [], [], [], []
    for v, n in zip(vals, N):
        if v is None:
            heights.append(0); lo_err.append(0); hi_err.append(0); present.append(False)
        else:
            pt, lo, hi = rate(*v, n)
            heights.append(pt); lo_err.append(pt - lo); hi_err.append(hi - pt); present.append(True)
    xs = [x[j] + offset for j in range(len(stages)) if present[j]]
    hs = [heights[j] for j in range(len(stages)) if present[j]]
    errs = [[lo_err[j] for j in range(len(stages)) if present[j]],
            [hi_err[j] for j in range(len(stages)) if present[j]]]
    ax.bar(xs, hs, w, yerr=errs, capsize=2, color=color, edgecolor="black",
           hatch=hatch, label=label, error_kw=dict(elinewidth=0.7))

ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=6)
ax.set_ylabel("Pooled NET per 1,000 ECGs\nvs. Neural-only (95% CI)", fontsize=7.5)
ax.tick_params(labelsize=7)
ax.legend(fontsize=5.8, frameon=True, facecolor="white", edgecolor="none",
          loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2)
fig.tight_layout()
fig.savefig("net_gain.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------------
# Figure 1: pipeline diagram. Uni-G and the wave-delineation model are
# shown as two separate measurement-source boxes (point 12): Uni-G feeds
# every internal result; the wave model feeds Chapman and the fair-
# comparison Meas-3 variant only.
# ---------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.6, 3.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 11.5)
ax.axis("off")


def box(x, y, w, h, text, fontsize=6.8, facecolor="white", linestyle="solid"):
    ax.add_patch(plt.Rectangle((x, y), w, h, fill=True, facecolor=facecolor,
                                edgecolor="black", linewidth=1.1, linestyle=linestyle))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, wrap=True, zorder=5)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="->", linewidth=0.9, color="black"))


C_INPUT = "0.92"
C_CLASSIFIER = "#A6CEE3"   # muted blue
C_UNIG = "#B2DF8A"         # muted green (Uni-G, internal)
C_WAVE = "#FFF2AE"         # muted yellow (wave model, Chapman / Meas-3)
C_COMBINER = "#FDBF6F"     # muted amber
C_DECISION = "#CAB2D6"     # muted purple

box(3.2, 9.7, 3.6, 1.2, "12-lead ECG\n(10 s, 500 Hz)", facecolor=C_INPUT)
arrow(4.4, 9.7, 1.9, 8.1)
arrow(5.6, 9.7, 5.4, 8.1)
arrow(5.6, 9.7, 8.3, 8.1)

box(0.2, 6.5, 3.4, 1.7, "Neural classifier\n(Ribeiro / ResNet)\nscore $p \\in [0,1]$",
    fontsize=6.6, facecolor=C_CLASSIFIER, linestyle="solid")
box(3.9, 6.5, 3.0, 1.7, "Uni-G\n(internal only)\nPR, QRS, HR,\n+6 V1/V6 amps.",
    fontsize=6.3, facecolor=C_UNIG, linestyle="dashed")
box(7.2, 6.5, 2.6, 1.7, "Wave model\n(Chapman,\nMeas-3)\nPR, QRS, HR",
    fontsize=6.3, facecolor=C_WAVE, linestyle="dotted")

arrow(1.9, 6.5, 4.3, 4.9)
arrow(5.4, 6.5, 5.0, 4.9)
arrow(8.5, 6.5, 5.7, 4.9)

box(2.0, 3.2, 6.0, 1.6, "Combiner\n(logistic regression / gradient\nboosting / tree evidence)\non score + measurements",
    fontsize=6.6, facecolor=C_COMBINER, linestyle="dashdot")

arrow(5.0, 3.2, 5.0, 2.0)

box(1.0, 0.6, 8.0, 1.3,
    "Decision (per diagnosis) + visible reason:\nwhich measurement, and in which\ndirection, changed it",
    fontsize=6.8, facecolor=C_DECISION, linestyle="dotted")

fig.tight_layout()
fig.savefig("pipeline.pdf")
plt.close(fig)

print("wrote net_gain.pdf and pipeline.pdf")

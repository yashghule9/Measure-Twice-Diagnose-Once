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
# Figure 2: pooled NET per 1,000 ECGs vs. Neural-only, for the
# full-measurement combiner (Measurements on dev/final test; Meas-3 on
# Chapman), across the three evaluations in this paper.
# Development: reports/12_unified_table.md -> \DevRateRibeiroGPerThousandECG;
#   ResNet point = \DevPooledNetGResnet (53, CI [21,85]) x1000 / 17,418
#   records (\NFoldsOneToEight) = 3.04 [1.21, 4.88], same transform.
# Final test: reports/14_final_test_folds910.md -> \TestRateRibeiroGPerThousandECG
#   (point only, no stored CI for this rate); ResNet point estimate is the
#   sum of its three per-diagnosis G NET values (\FinalResnetGOneAVB=18,
#   \FinalResnetGCRBBB=13, \FinalResnetGCLBBB=2, summing to 33, the same
#   pooling-by-summation already used for \DevPooledNetG) x1000 / 4,381
#   final-test ECGs (\NFoldsNineTen) = 7.53; no CI plotted for this one bar,
#   since summing per-diagnosis CI bounds would not be a valid pooled
#   bootstrap interval.
# Chapman: numbers.tex \ChapRateRibeiroGlitePerThousandECG /
#   \ChapRateResnetGlitePerThousandECG (derived, same transform, see numbers.tex).
# ---------------------------------------------------------------------
stages = ["Development\n(folds 1-8)", "Final test\n(folds 9+10)", "Chapman\n(external)"]
ribeiro_rate = [8.6, 5.71, -3.14]
ribeiro_lo = [5.91, None, -4.38]
ribeiro_hi = [11.25, None, -1.91]
resnet_rate = [3.04, None, 4.73]
resnet_lo = [1.21, None, 3.51]
resnet_hi = [4.88, None, 5.95]

# Final-test ResNet rate: NET 33 (sum of per-diagnosis G NET: 18+13+2) over
# N final-test ECGs (4,381), same transform as the other points; CI from
# summing per-diagnosis CI bounds is not exact for a pooled bootstrap, so
# only the point estimate is plotted for this one bar (no whisker) -- the
# pooled bootstrap CI for G on the final test is reported in prose/Table
# in main.tex (NET 25 [5,47] for Ribeiro; ResNet pooled G NET is not
# separately reported as a single pooled number in results/31, so this
# bar uses the per-diagnosis sum as a point estimate only).
resnet_rate[1] = round(33 * 1000 / 4381, 2)

x = np.arange(len(stages))
w = 0.35

fig, ax = plt.subplots(figsize=(3.4, 2.6))


def err(vals, los, his):
    lo_err = [0 if lo is None else v - lo for v, lo in zip(vals, los)]
    hi_err = [0 if hi is None else hi - v for v, hi in zip(vals, his)]
    return [lo_err, hi_err]


ribeiro_err = err(ribeiro_rate, ribeiro_lo, ribeiro_hi)
resnet_err = err(resnet_rate, resnet_lo, resnet_hi)

b1 = ax.bar(x - w / 2, ribeiro_rate, w, yerr=ribeiro_err, capsize=3,
            color="0.85", edgecolor="black", hatch="", label="Ribeiro",
            error_kw=dict(elinewidth=0.8))
b2 = ax.bar(x + w / 2, resnet_rate, w, yerr=resnet_err, capsize=3,
            color="0.4", edgecolor="black", hatch="///", label="ResNet",
            error_kw=dict(elinewidth=0.8))
ax.axhline(0, color="black", linewidth=0.6)
ax.set_xticks(x)
ax.set_xticklabels(stages, fontsize=6.5)
ax.set_ylabel("Pooled NET per 1,000 ECGs\nvs. Neural-only (95% CI where available)",
              fontsize=7.5)
ax.tick_params(labelsize=7.5)
ax.legend(fontsize=7, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig("net_gain.pdf")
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

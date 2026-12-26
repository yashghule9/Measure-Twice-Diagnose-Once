# The learned rules, in plain English

For a cardiologist reviewer. These are small decision trees, learned automatically
from PTB-XL folds 1-8 only (folds 9 and 10 were never looked at while building
them). Nobody wrote these rules by hand; they came out of the measurements and
the diagnosis labels. Three diagnoses, one tree each. The tree was re-learned
eight times (once per held-out fold, "out-of-fold"), so a record is always
scored by a tree that never saw it. The thresholds below are the ones that
showed up in every one of the 8 re-learned trees (1AVB, CLBBB) or in 7 of 8
(CRBBB) - they are not an average chosen after the fact.

**How to read "evidence."** Each leaf of a tree carries a number:
`log[ P(leaf | disease present) / P(leaf | disease absent) ]`, smoothed by
adding one "virtual" case to each side so a leaf with few examples doesn't
report a wild number. Above zero = this pattern is more common in people who
have the diagnosis than in people who don't, so it counts *for* the diagnosis.
Below zero counts *against* it. **A missing measurement always gives 0 (no
evidence), never a guess.**

This evidence number is one of two inputs to the full system (the other is
the neural network's own score); see `reports/10_phase4_rules.md` for whether
combining them actually helps.

---

## First-degree AV block (1AVB)

**The whole rule, learned from data (identical across all 8 refits):**

> If the PR interval is **greater than 205 ms**, that counts *for* 1AVB
> (evidence **+2.3**, averaged over the 8 refits).
> If the PR interval is **205 ms or less**, that counts mildly *against* it
> (evidence **-1.0**).
> If the PR interval is missing, there is no evidence either way.

This is a single yes/no question (tree depth 1, as specified) - deliberately
the simplest of the three, because 1AVB is itself a single-measurement
diagnosis.

**Compared with the published criterion:** the 2018 ACC/AHA/HRS bradycardia
guideline (chunk `Heart_Block_1st.diagnostic#definition-table-3-of-source-guideline`)
defines 1AVB as a PR interval **above 200 ms** with every P wave conducted.
The learned cut-off, 205 ms, is 5 ms higher - close, but not identical. No
adjustment was made to force a match; the 5 ms gap is reported as found.

**Caveat:** PR interval is not a valid measurement in atrial fibrillation
(no discrete P wave exists to time). The label-check done before this phase
(`reports/09_part_a_checks.md`, section A4) found real disagreement between
the PR>200ms rule and the 1AVB label independent of this; about 31% of the
disagreement traces to AFIB records where the PR measurement itself should
not be trusted. This rule, like the published one, gives no special handling
for that case - a limitation worth fixing before this is used clinically,
not before this pilot.

---

## Complete right bundle branch block (CRBBB)

**The dominant pattern, from a representative refit (fold 1 of 8; every
refit uses the same three measurements at the top of the tree, in slightly
different order/thresholds - see below for the across-fold range):**

> Start with the **R' wave in V1** (the second upward deflection - the
> defining feature of an rSR' pattern).
> - If R' in V1 is **small or absent (≤ ~0.5 mV)**:
>   - and the R wave in V1 is also small (≤ ~0.75-0.79 mV) and QRS is not
>     wide (≤ ~130 ms): this is the ordinary, non-blocked pattern - by far
>     the most common leaf (about 14,000 of the ~17,400 records in every
>     refit) - evidence **strongly against** CRBBB (about **-2.1 to -3.8**).
>   - the remaining small-R'-wave branches (wide QRS without R', or a deep
>     S wave in V1 without R' or R) are rarer and give weak-to-moderate
>     evidence either way (roughly -0.6 to +5.0 depending on the exact
>     combination - see `results/19_phase4_trees.json` for every leaf).
> - If R' in V1 is **clearly present (> ~0.5 mV)** - the classic rSR'/rsR'
>   shape:
>   - and QRS is **wide (above ~129-137 ms, varies slightly by refit)**:
>     this is the textbook complete-block pattern - evidence **strongly for**
>     CRBBB (about **+3.3 to +6.0**, the strongest support in the whole tree).
>   - if QRS is not yet wide, the R' pattern alone still gives weaker support
>     (about **+1.9 to +3.8**).

This matches the clinical definition closely: an R' wave in V1 plus a wide
QRS is exactly the rSR'/rSR' complex the guideline describes, and the tree
found it from measurements alone, without being told the clinical rule.

**Compared with the published criterion:** 2009 AHA/ACCF/HRS Part III
(chunk `RBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults`)
requires QRS ≥ 120 ms plus an rsr'/rSR'/rsR' pattern in V1 or V2, with a wide
S wave in I and V6. The tree's own QRS threshold, where it appears, clusters
around **129-137 ms** - noticeably higher than the published 120 ms. The
tree never explicitly uses the S-wave-in-I-or-V6 criterion (that measurement
was not in the candidate feature set offered to it); it substitutes R-wave-
in-V1 and R'-amplitude splits instead, which capture similar information.
No adjustment was made to force the thresholds to match.

---

## Complete left bundle branch block (CLBBB)

**The dominant pattern (fold 1 of 8; the top QRS split is identical, at
133-135 ms, in all 8 refits):**

> Start with **QRS duration**.
> - **QRS ≤ ~121 ms**: ordinary pattern, by far the most common leaf
>   (about 13,650-13,900 of ~17,400 records in every refit) - evidence
>   **strongly against** CLBBB (about **-4.1 to -4.2**).
> - **QRS ~121-133 ms** (borderline-wide but not yet at the learned
>   threshold): weak evidence, close to neutral either way (about **-0.1 to
>   +3.1**, depending on whether the V1 R-wave is also absent).
> - **QRS > ~133-135 ms** (clearly wide): now the tree looks at **V6**.
>   - If V6 shows **no Q wave** (the Q-wave amplitude is at or above zero -
>     i.e. absent, matching the published "no q wave in V6" criterion)
>     *and* no deep S wave in V6: this is the strongest leaf in the whole
>     tree - evidence **strongly for** CLBBB (about **+5.6 to +5.8**, and
>     the single largest positive leaf by record count, 300+ records in
>     every refit).
>   - If V6 *does* show a Q wave, or a deep S wave, the evidence is weaker
>     (roughly +0.8 to +3.6) - these are patterns the guideline's "no q wave"
>     criterion specifically excludes, and the tree found the same thing on
>     its own.

Again, this reproduces a textbook feature (wide QRS with an absent Q wave in
V6) without being told it in advance.

**Compared with the published criterion:** 2009 AHA/ACCF/HRS Part III
(chunk `LBBB.diagnostic#diagnostic-criteria-table-3-of-source-guideline-adults`)
requires QRS ≥ 120 ms, broad/notched/slurred R in I, aVL, V5, V6, and no q
wave in I, V5, V6. The tree's QRS threshold (133-135 ms) is noticeably
*higher* than the published 120 ms - a bigger gap than either of the other
two diagnoses. It does independently reproduce the "no q wave" idea, using
V6 specifically (the only V6 measurement offered to it) rather than I/V5/V6
together. No adjustment was made to force a match.

---

## What this does and doesn't mean

These trees were learned to predict the PTB-XL diagnosis label from
measurements alone - they were never shown the label at scoring time (see
`src/data/folds.py` and the out-of-fold scheme), and never saw fold 9 or
fold 10. The fact that they reproduce recognisable textbook shapes (rSR' in
V1 for CRBBB, no-Q-in-V6 for CLBBB) without being told the textbook rule is
a reassuring sign the trees are not memorising noise. Whether *combining*
this evidence with the neural network's own score actually fixes more cases
than it breaks is a separate question, answered in
`reports/10_phase4_rules.md` - and for 1AVB and CLBBB, the honest answer in
this pilot is "not clearly enough to pass the pre-committed gate."

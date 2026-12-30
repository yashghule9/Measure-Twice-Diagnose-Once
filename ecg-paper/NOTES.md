# NOTES on this draft

Per-point code verification (the "what code was read, what it showed, what
was corrected" ledger) lives in `METHODS_CHECK.md`. This file is the
shorter running summary: current state, open items, and what's still only
a TODO.

## Current state
`main.tex` is the only draft (IEEEtran, `\documentclass[conference]{IEEEtran}`),
compiled to `main.pdf`, **8 pages including references**. Compiles clean:
zero LaTeX errors, zero undefined references/citations, verified by
rendering all 8 pages to PNG and reading each one directly. Abstract is
205 words, one paragraph, no citations (within the 150-250 word target).
No AI-use statement (removed per the user's last two instructions before
this pass; this pass's own instructions did not ask to re-add it).

This is "Pass 3": a 12-point correction round (numbered 2-12 by the user;
"1." was never sent -- flagged to the user, not guessed at) plus a
read-only repository security/privacy audit (item 13, full results in
`REPO_AUDIT.md`). Full verification detail in `METHODS_CHECK.md`'s
"Pass 3" section. Headline items:
- "Measurements won on every diagnosis" overclaim removed: per
  `results/21_unified_table.json`, gradient boosting actually beat it on
  1AVB's NET and F1, and on CRBBB's AUPRC -- only the pooled claim holds.
- The ontology is now described as this project's own asset (one
  sentence, sourced from `kb/README.md`), not "an external ontology."
- "Transfers to a second classifier" reworded to "also examined with a
  second classifier" (combiners are fit separately per classifier --
  Pass 2 already established this; only the wording was still wrong).
- A real cross-reference bug found and fixed: two of three
  `\ref{sec:cutoffs}` uses actually meant the pass-mark criterion
  (Section III-I), not the cut-off-threshold section (III-G) the label
  pointed to. The null-control ("D") description was also wrong --
  it said "measurement inputs replaced by independent noise," but the
  code (`scripts/19_phase4_rules.py`, `scripts/20_system_e.py`) shuffles
  training **labels**, same as the pass-mark text already correctly
  said; both now agree.
- Chapman exclusions: confirmed directly from
  `configs/chapman_exclusion_rules.yaml` and
  `scripts/47_chapman_exclusion_counts.py` that exclusions are
  signal-quality-only (unreadable file, flat/invalid lead, exact
  duplicate signal -- 2,1697,87) and never label-based; the draft's
  "signal- or label-quality checks" wrongly implied otherwise, fixed.
- Figures 2 and 3 both had a real, visually-confirmed layout bug (legend
  over an error bar; a measurement label sitting on its own trace) --
  both fixed and re-rendered to PNG to confirm, not just recoded.
- `REPO_AUDIT.md` created: finds one real "don't publish" item (the
  cardiologist review's `ANSWER_KEY_do_not_share.json`, still tracked),
  one licensing question to decide (the 7 copyrighted guideline texts
  and SNOMED-CT codes in `kb/`), and a personal-path/portability cleanup
  item (hardcoded `C:\Users\physi\...` paths in 8 scripts, 4 manifests,
  `kb/guidelines/chunks_meta.json`, and 11 committed log files) -- no
  secrets, no dataset copies, no model weights, no teammate's commits.

This is the "Final correction round" pass (15 points, a 4-point
cardiologist-review cleanup, and the GitHub link), on top of the prior
13-point correction pass. Full details of every change and what was
verified against which file are in `METHODS_CHECK.md`'s "Pass 2" section.
Headline items from this pass:
- Rules is now called "learned decision-tree rules" throughout; Table I
  states accurately that its trees may split on any of the 9 candidate
  measurements (1AVB uses only PR; CRBBB/CLBBB used up to 3-8 different
  ones across folds), not "the single most diagnostic measurement."
- The REDESIGN HISTORY paragraph was rewritten from scratch: Rules passed
  its gate for CRBBB only (not "at least one diagnosis" vaguely), Ontology
  was the one approved redesign (chosen after Rules failed, not a redesign
  of itself), Measurements was a comparison method from early on and was
  promoted to the main method only after development results were in. The
  claim that Ontology itself had "a first version fit on raw values" was
  removed: no script or note found supports it.
- All false-alarm/cases-lost numbers are now stated as plain totals
  ("N more cases caught/lost"), not as rates mislabeled "per 1,000" or as
  bare negative numbers needing a parenthetical explainer.
- Chapman matched cut-offs: corrected to say the pretrained classifier
  worsened on both false alarms and cases lost (not a trade); only the
  ResNet showed a genuine sensitivity-for-specificity trade.
- New Table II: pooled NET [CI] for every method, both classifiers, final
  test (ResNet Measurements = 33 [14, 52], as given).
- Figure 2 rebuilt: Measurements and Meas-3 now shown as separate series
  across development, final test, and Chapman (Measurements' bars are
  simply absent at Chapman, since it was never run there).
- Figure 3 regenerated with larger text; a title that had been silently
  clipped by the axes boundary in the previous pass was caught and fixed
  (shortened + resized), and the caption now states the real selection
  rule (a fixed random seed, not hand-picked).
- Author block: "Yash, TODO" (was fully blank). AI-Use Statement restored
  (it had been removed one turn before this pass's instructions, which ask
  for it back). GitHub link added to Data and Code Availability.

One unresolved conflict from this pass, flagged in `METHODS_CHECK.md`: the
instructions said Related Work ref [3] (the knowledge-fused network) has no
knowledge graph; the prior pass's own verification had concluded the
opposite. Two web-fetch attempts to re-read the paper in this pass were
both blocked (CAPTCHA, then HTTP 503). This pass's wording was applied as
instructed, but is not independently confirmed either way.

Earlier CinC-kit attempt (`main_cinc.tex`/`main_cinc.pdf`, `cinc.cls`,
`cinc.bst`, `template.tex`) remains abandoned and unused; harmless dead
files, deletable whenever convenient.

All five previously-requested tables/figures remain present, plus the new
Table II (pooled final-test NET) added this pass.

## Open items -- genuinely the user's to decide, not guessable
1. **Author and funding** -- "Yash" is in, a second co-author slot is
   TODO, as are affiliation/email, author-contributions statement, and
   funding/acknowledgment text.
2. **Data/code availability** -- GitHub URL is now in; licence still TODO.
3. **OntoDiagnose** -- still unverifiable under that name after three
   search attempts across two passes; still out of `references.bib`.
4. **RESOLVED (2026-12-28):** jin2024knowledgefused's mechanism was
   re-checked directly against the PMC full text (PMC10901870). Confirmed:
   no knowledge graph anywhere in the paper; "medical diagnosis knowledge"
   is implemented as a "Medical Post-processing Module" applying
   RR-interval-based clinical criteria to correct sinus bradycardia/
   tachycardia predictions after the network's output. External validation
   on MIT-BIH, CODE, and PTB-XL is confirmed ("used to verify
   generalization"), with detailed numeric results only in Supplementary
   Tables 2-5/Discussion, not the main text. **The current draft's wording
   is correct; the prior pass's "has a knowledge graph" claim was the
   error**, now superseded.
5. **Knowledge-fused network's MIT-BIH/CODE/PTB-XL numeric results** --
   known to exist only in that paper's supplementary material, not
   fetched.

## Cardiologist review
The 70-record review-pack mention was removed from Limitations this pass,
per instruction. Limitations now contains exactly one sentence on this
topic: "Labels were taken from the published datasets, and no independent
clinician reviewed them or the model errors." No clinical-use or
expert-review claim appears anywhere in the draft (checked by a
full-document grep for "clinician"/"clinical" and read in context).

## What the draft deliberately never claims
Per every pass's standing instruction: not clinically ready, does not
generalize, the ontology does not improve accuracy by itself, and
measurements are not shown to be unable to help on external data in
general -- only that this specific fitted combiner, on this dataset,
did not transfer, for a cause the paper states plainly it could not
establish.

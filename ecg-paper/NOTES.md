# NOTES on this draft

Per-point code verification (the "what code was read, what it showed, what
was corrected" ledger) lives in `METHODS_CHECK.md`. This file is the
shorter running summary: current state, open items, and what's still only
a TODO.

## Current state
`main.tex` is the only draft (IEEEtran, `\documentclass[conference]{IEEEtran}`),
compiled to `main.pdf`, **8 pages including references**, within the 7-8
page target. Compiles clean: zero LaTeX errors, zero undefined references/
citations. One cosmetic overfull hbox (3.98pt, invisible at normal
magnification) and ten cosmetic underfull hboxes (narrow table cells,
badness only) remain; none produce a visible defect, confirmed by
rendering all 8 pages to PNG and reading each one directly. Abstract is
250 words, one paragraph, no citations.

Earlier CinC-kit attempt (`main_cinc.tex`/`main_cinc.pdf`, `cinc.cls`,
`cinc.bst`, `template.tex`) is abandoned per the user's explicit override
("do not use the CinC template ... keep IEEEtran") and was not regenerated
this pass; `cinc.cls`/`cinc.bst`/`balance.sty`/`template.tex` are dead
files left over from that attempt, harmless to delete whenever convenient.

Five figures/tables the user asked for by name are all present: Table I
(methods compared + measurements used, doubles as the plain-name legend),
Table II (full final-test results: F1/sensitivity/specificity/precision/
AUPRC/fixed/broken/NET, every method x diagnosis x classifier), Table III
(Chapman, split into newly-caught/FA-removed/missed/new-FA), Table IV
(wave-model error: LUDB, QTDB, bias vs. Uni-G/12SL), Figure 3 (one real
fixed case + one real broken case, same fixed-seed example list, both
from folds-1-8 development data only).

## Open items -- genuinely the user's to decide, not guessable
1. **Author and funding** -- still TODO (blank), per "remove author name
   for now" from an earlier pass; no name given since.
2. **Data/code availability** -- repository URL and licence still TODO;
   not yet told whether/where code will be released.
3. **Title vs. CinC's "no abbreviations" rule** -- moot now that CinC's
   template itself is dropped (IEEEtran has no stated title-abbreviation
   rule found), so this is no longer a live compliance issue; left in
   `METHODS_CHECK.md`'s history for the record.
4. **OntoDiagnose** -- still unverifiable under that name after three
   search attempts across two passes; still out of `references.bib`.
5. **Knowledge-fused network's MIT-BIH/CODE/PTB-XL numeric results** --
   known to exist only in that paper's supplementary material, not
   fetched; the draft's wording reflects only what the main text itself
   states, not a numeric claim from the supplement.

## Cardiologist review
Still unchanged: no clinician review has been conducted. The 70-record
review pack exists (`results/38_cardiologist_review/`, 70.0% flagged
`validated_by_human`) and is cited in Limitations/Table context; no
review result appears anywhere in the draft, nothing invented.

## What the draft deliberately never claims
Per every pass's standing instruction: not clinically ready, does not
generalize, the ontology does not improve accuracy by itself, and
measurements are not shown to be unable to help on external data in
general -- only that this specific fitted combiner, on this dataset,
did not transfer, for a cause the paper states plainly it could not
establish.

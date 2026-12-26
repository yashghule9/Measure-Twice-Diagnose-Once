# Working rules — OntoBeat / "Measure Twice, Diagnose Once"

This repo is a from-scratch test of one claim: evidence measured directly from the
ECG (PR, QRS, QT, rate, wave shape) can correct a neural classifier's mistakes, with
a visible reason for every change. It is a pilot, not a proven result.

We are writing a **new** paper, not repairing the old "An Auditable Neuro-Symbolic
Framework for 12-Lead ECG Differential Diagnosis" draft in `ECGenius-Ontology-CDSS`.
Nothing from that paper's results is reused. Only three checked assets are reused:
the 35-node ontology, the 79 guideline chunks, and the wave (P/QRS/T delineation)
model from `ecgenius-specialist-experts/ecgenius-wp5`.

## Rules

- **Never invent results.** Every number in a report or table comes from a file in
  `results/` written by code.
- **Fold 10 stays locked.** The data loader raises an error if fold 10 is requested
  before Phase 7. No looking, plotting, or counting errors on it.
- **Stop at gates.** Phase 6 does not start without Parth's written go-ahead after
  the Phase 5 pilot report. Phase 3 does not start until Parth has seen the ResNet
  design, expected training time, and settings.
- **No label leakage.** Rules use measurements only — never diagnosis labels at
  prediction time, PTB-XL report text, or 12SL automatic statements.
- **Do not tune to win.** Settings and the pass mark go in `configs/` and are
  committed before fold 9 is scored.
- **Missing means unknown.** A missing measurement gives no evidence. Never filled
  in or treated as normal.
- **Report bad results too.** State failures plainly; do not work around them.
- **Do not edit the original project files.** `ECGenius-Ontology-CDSS` and
  `ecgenius-specialist-experts` are read-only sources. Copy what's needed into
  `kb/` here.
- **Make it repeatable.** Fixed seeds, pinned packages, commit after each phase,
  tick `PROGRESS.md`.
- **Chapman-Shaoxing is an external test only**, for the new ResNet, run once,
  never used for training, rule-learning, cut-offs, or design choices.
- **LightV2** (the old classifier) is used only if its training-data provenance is
  CONFIRMED by an artifact (script, config, log, or checkpoint metadata) — not by
  documentation alone. See `reports/00_lightv2_verification.md`. As found, it is
  **not** used in this project: provenance came back DOCUMENTED ONLY, not CONFIRMED.
- **Record every design decision** with its reason and date in `PAPER_NOTES.md`.

## Local environment note

This machine's global Python has a broken `langsmith` pytest plugin (pydantic/
ForwardRef incompatibility) that crashes `pytest` on collection. Always run
tests as `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest ...`.

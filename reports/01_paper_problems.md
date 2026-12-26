# Old-paper problems not to repeat

This is not a repair list — Parth's decision is to write a new paper and reuse
only checked assets (ontology, guideline chunks, wave model). This file exists
so the same mistakes aren't repeated silently. **None of the numbers below are
reused as results in this project.**

## 1. The Chapman-Shaoxing evaluation's train/test split is unrecoverable

`docs/final_results.md`'s headline numbers (Top-1 0.808, Top-3 0.973, n=4,447) and
every ablation table built on `ECG_EXACT_TEST_SET.csv` may be measured on records
LightV2 was trained on. `data/processed/splits/{train,val,test}_ids.txt` are 0
bytes in every commit that touches them (confirmed in
`reports/00_lightv2_verification.md`) — the original partition cannot be
reconstructed. This affects, at minimum:

- the Tables I-IV numbers the build plan's Phase 1 originally wanted recomputed
  (Top-3 duplication across cohorts, the 1,760-vs-1,770 count, the 4,447-vs-100
  cohort mismatch);
- the ablation progression and per-class win-rate tables in `docs/final_results.md`
  §4-5;
- the "zero critical diagnoses missed" / Tier-1 recall 1.0 headline, which the old
  project's own author already confirmed is not real (`docs/FINDING_model_label_space_gap.md`).

**Not fixed here.** This project doesn't touch Chapman until Phase 7, and then
only as a locked, run-once external test of the *new* ResNet — never for design,
training, or rule-setting, and never scored against LightV2.

## 2. Two separate knowledge graphs, described in places as one

`ontology/labels.csv` (35 nodes: 1 root + 5 categories + 22 diagnoses + 7
patterns) and `ecgenius_v2/knowledge_base/relationships/{nodes,edges}.yaml` (a
different schema: Disease/Finding/Symptom/Investigation/Treatment/RiskScore nodes,
SUGGESTS/DIFFERENTIATES_FROM/etc. edges) are not the same file, and symptom nodes
(e.g. `symptom.palpitations`) exist only in the second one. A paper description
that counts "35 nodes including palpitations" conflates the two. This project
keeps them as two separate, explicitly labelled copies in `kb/` (see
`kb/README.md`) — canonical labels from the first, relationships from the second,
not merged.

## 3. Safety claim: seven Tier-1 conditions, LightV2 can emit one

`ontology/triage.csv` marks exactly **7** labels tier=1:

| Tier-1 label | Can LightV2 emit it directly? |
|---|---|
| STEMI | **No** — no trained class maps to it (`STE` exists but maps to the `ST_Elevation` pattern, not the STEMI diagnosis) |
| VF | **No** — no ventricular-fibrillation class was trained (`VFW`/`VEB`/`VPB` are fusion/escape/premature beats, not VF) |
| VT | **No** — no ventricular-tachycardia class was trained |
| Heart_Block_3rd | **Yes** — via trained class `3AVB` |
| Heart_Block_2nd_MobitzII | **No** — `2AVB` (unspecified) and `2AVB1` (Mobitz I) are trained classes; `2AVB2` (Mobitz II) is not |
| NSTEMI | **No** — no trained class maps to it directly (reachable only as a candidate via the knowledge graph, from `ST_Depression`/`TWI`) |
| Brugada | **No** — no trained class |

Only **1 of 7** Tier-1 labels has a directly trained class. The codebase's own
deterministic "safety bypass" (`ecgenius_v2/safety/critical_patterns.py`) is
explicitly a curated subset of only 4 of these 7 (`STEMI, VF, VT,
Heart_Block_3rd`) — meaning even the code doesn't claim to bypass-protect against
all 7 the paper's triage table lists, and 3 of those 4 bypassed labels are
themselves unreachable from the model's actual output. This is a pre-existing,
already-acknowledged gap (`docs/FINDING_model_label_space_gap.md`), restated here
because it bears directly on any safety claim a new paper might want to make:
**this project makes no Tier-1/safety claim** unless Phase 8 computes one fresh,
on labels the chosen classifier(s) can actually emit, against data that exists —
per the build plan's own Phase 8 rules.

## Not done here

Per Parth's instruction, no old Chapman result, table, or claim is recomputed or
reused as a test result in this project. This file only exists so the next
person doesn't repeat the three problems above.

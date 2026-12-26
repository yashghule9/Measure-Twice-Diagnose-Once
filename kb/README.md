# Knowledge-base assets — copied, read-only, not edited here

Copied from `C:\Users\physi\ECGenius-Ontology-CDSS` on 2026-12-26. The originals
are never edited; if these need a change, it happens here, in the copy.

| File | Role | Status |
|---|---|---|
| `ontology/labels.csv` | The 35-node ontology (1 root + 5 categories + 22 diagnoses + 7 patterns). **Canonical for labels.** | As-is from source |
| `ontology/mappings.csv` | label_id → SNOMED/ICD-10/guideline reference | As-is from source |
| `ontology/rules_UNVALIDATED.csv`, `rules_v2_UNVALIDATED.csv` | Hand-authored clinical rules | **Reference only — no cardiologist has reviewed these.** Not used as ground truth; may inform what to compare Phase 4's learned cut-offs against. |
| `relationships/nodes.yaml`, `edges.yaml` | The second graph (Disease/Finding/Symptom/Investigation/Treatment/RiskScore nodes; SUGGESTS/DIFFERENTIATES_FROM/PRESENTS_WITH/REQUIRES/TREATED_BY/RISK_INCREASED_BY/CONTRAINDICATES edges). **Source for relationships**, kept separate from the 35-node label ontology, not merged. | As-is from source |
| `guidelines/chunks_meta.json` | The 79 guideline chunks (chunk_id, text, section_type, disease_ids, guideline_source) | As-is from source |
| `guidelines/source/*.md` | The 7 guideline documents the 79 chunks were extracted from | As-is from source |

Not copied: the CPT (conditional-probability) table for Bayesian symptom/history
fusion (`history_module/history_rules.csv`) — out of scope for a measurement-only
pilot; patient history is a secondary, clearly-marked-simulated track per the
build plan (task 6.6), not part of this project yet.

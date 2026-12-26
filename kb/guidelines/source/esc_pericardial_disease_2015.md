---
document_id: esc_pericardial_disease_2015
title: "2015 ESC Guidelines for the diagnosis and management of pericardial diseases"
source_url: https://pmc.ncbi.nlm.nih.gov/articles/PMC7539677/
license_note: "PMC open-access full text (PMC7539677)."
retrieved: 2026-07-17
disease_ids: [Pericarditis]
---

## Diagnostic criteria — Acute Pericarditis {disease_id: Pericarditis}
Diagnosis requires **≥2 of 4** criteria:
1. Chest pain (present in 85–90% of cases) — sharp, pleuritic, improved by sitting up and leaning forward
2. Pericardial friction rub (≤33% of cases) — superficial scratchy/squeaking sound
3. ECG changes (up to 60% of cases) — widespread ST elevation or PR depression
4. Pericardial effusion (up to 60% of cases) — generally mild

## ECG findings {disease_id: Pericarditis}
- Widespread ST-segment elevation is the typical hallmark (contrast with STEMI's regional/contiguous-lead pattern — this is the key `DIFFERENTIATES_FROM` edge vs. STEMI in the KG, §3 of the architecture doc).
- PR-segment depression in the acute phase.
- Low QRS voltages and electrical alternans may appear (suggests associated effusion).
- Mechanism: changes reflect epicardial inflammation; the parietal pericardium itself is electrically inert.

## First-line treatment {disease_id: Pericarditis}
- NSAIDs or aspirin — mainstay of therapy.
- Colchicine added at low, weight-adjusted dose — improves response rate, reduces recurrence.
- Physical activity restriction until symptom resolution and CRP normalization.

## Differentiating from STEMI / myocarditis {disease_id: Pericarditis}
- Echocardiography excludes the regional wall-motion abnormality typical of a coronary distribution (pericarditis doesn't cause focal wall-motion defects; STEMI does).
- Elevated troponin/CK-MB suggests myopericarditis overlap rather than pure pericarditis.
- Cardiac MRI can distinguish mixed inflammatory forms and exclude ischemic necrosis.
- Clinical context + risk-factor assessment guides the decision to proceed to coronary angiography when the picture is ambiguous.

This is a clean, complete extraction — good candidate for the `Pericarditis` disease card's `diagnostic_criteria`, `ecg_findings`, `differentials` (vs. `Anterior_STEMI`/`STEMI`, discriminating on ST-elevation morphology + PR depression), and `treatment_priority` fields.

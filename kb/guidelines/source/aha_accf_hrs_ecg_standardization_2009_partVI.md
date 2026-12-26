---
document_id: aha_accf_hrs_ecg_standardization_2009
part: "Part VI — Acute Ischemia/Infarction"
title: "AHA/ACCF/HRS Recommendations for the Standardization and Interpretation of the Electrocardiogram: Part VI"
source_url: https://fd.org.ua/wp-content/uploads/2019/03/AHAA-CCF-HRS-Recommendations-for-the-Standardization-and-Interpretation-of-the-Electrocardiogram-Part-VI.pdf
license_note: "Third-party open PDF mirror of the 2009 Circulation/JACC scientific statement — verify against the official ahajournals.org/jacc.org version before citing in the paper; not the publisher's own hosted copy."
retrieved: 2026-07-17
disease_ids: [STEMI, NSTEMI, ST_Elevation, ST_Depression, TWI]
---

## STEMI — ST-segment elevation criteria {disease_id: STEMI, ST_Elevation}
- General threshold: ST-segment elevation ≥1 mm in ≥2 contiguous leads, in anatomically related territories.
- Threshold specificity is demographic-dependent — enhanced specificity considerations apply in younger patients and women (exact mV cutoffs by lead/age/sex not fully captured in this extraction; pull full Part VI text for V2/V3-specific age/sex thresholds if disease-card precision is needed).
- Regional ST-elevation patterns correlate to specific culprit-vessel territories (LAD / LCx / RCA) — useful for the `hierarchy`/`differentials` fields on the STEMI disease card (e.g. anterior vs inferior vs lateral).

## NSTEMI / ischemia — ST depression and T-wave criteria {disease_id: NSTEMI, ST_Depression, TWI}
- ST depression: horizontal or downsloping depression indicates ischemia; significance threshold is analogous in magnitude to the elevation criteria.
- T-wave changes: "postischemic T-wave changes," including inversion in contiguous leads, suggest active ischemia or prior infarction (relevant to Wellens-pattern handling under `TWI`).
- ST changes localize to vascular territories the same way elevation does — helps identify the culprit vessel for NSTEMI too.

## Cross-cutting principle {disease_id: STEMI, NSTEMI, ST_Elevation, ST_Depression, TWI}
- Contiguous-leads requirement: changes must appear in anatomically continuous lead groups to be attributed to acute coronary pathology rather than artifact or a chronic baseline pattern.
- Clinical correlation with symptoms, troponin, and serial ECGs remains essential — ECG criteria alone are necessary but not sufficient for diagnosis.

## Extraction notes
This extraction is from a third-party PDF mirror, not the AHA/JACC-hosted original — the official page (ahajournals.org/doi/10.1161/circulationaha.108.191098, jacc.org/doi/10.1016/j.jacc.2008.12.016) blocks automated fetch. Exact millivolt thresholds by lead position/age/sex (the full Part VI table) were not fully captured — pull the source PDF directly (already downloaded to the tool's scratch output this session) if disease-card precision requires exact cutoffs rather than the "~1mm in 2 contiguous leads" general rule.

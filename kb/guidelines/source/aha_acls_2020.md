---
document_id: aha_acls_2020
title: "American Heart Association Guidelines for CPR and Emergency Cardiovascular Care (ACLS)"
source_url: https://cpr.heart.org/en/resuscitation-science/cpr-and-ecc-guidelines/adult-basic-and-advanced-life-support
license_note: "AHA's own public resuscitation-science resource page. NOTE: this live page now reflects a 2025 guideline update, not the 2020 edition originally listed in the manifest — AHA guidance in this area is revised on a rolling basis. Verify which edition your safety-layer citations should reference."
retrieved: 2026-07-17
disease_ids: [VF, VT]
---

## VF / pulseless VT — immediate management {disease_id: VF, VT}
- "Early defibrillation is essential for survival when sudden cardiac arrest results from VF or pulseless ventricular tachycardia."
- Immediate defibrillation is recommended when VF is witnessed and a defibrillator is immediately available.
- In unmonitored arrests, brief CPR (~30 seconds) is recommended before defibrillation.

## Gap — bradycardia / complete heart block not covered here {disease_id: Heart_Block_3rd}
This section of the AHA resuscitation-science site (adult basic life support) explicitly does **not** address symptomatic bradycardia or complete heart block management (atropine dosing, transcutaneous pacing indications) — that content lives in the ACLS bradycardia algorithm / adult tachycardia-bradycardia part of the full guideline, which was not reachable via automated fetch this session. `ontology/triage.csv` already encodes the operational actions for `Heart_Block_3rd` ("Emergent temporary pacing — cardiology stat") and `VF` ("Start ACLS — immediate defibrillation") independently of this document — the safety layer (architecture doc §9) does not strictly require the full guideline text to function, since its action strings are already sourced from cardiologist-reviewed `triage.csv`. This guideline extraction is for RAG-grounding of MedGemma's explanations, not a blocker for the safety layer itself.

## Edition note
Confirm with the current AHA site whether the 2025 update materially changes VF/VT defibrillation timing versus the 2020 edition before citing a specific year in the paper.

# LightECGNet v2 — training-provenance verification (read-only)

Date: 2026-12-26. Method: `git log`/`git show` across the full history of
`ECGenius-Ontology-CDSS`, direct inspection of `lightv2_ft_fold0.pt`'s tensors via
`torch.load`, and reading of the non-empty source files. Nothing was downloaded,
trained, or edited. Per Parth's rule: **only CONFIRMED passes** — a claim is
CONFIRMED only if an executable artifact (script, config matching the real
architecture, log, or checkpoint metadata) demonstrates it, not if it is only
asserted in a comment or doc.

## Findings

| Question | Verdict | Evidence |
|---|---|---|
| What was `lightv2_p1_fold*.pt` ("phase-1", the "ft" checkpoint's starting weights) trained on? | **UNKNOWN** | `training/train.py`, `trainer_utils.py`, `validate.py` were committed once (`d48ca94`) as 0-byte placeholders and never touched again in the entire git history. A real binary checkpoint for `lightv2_p1_fold2` was committed once (`7cb0bf8`) but no longer exists in the working tree; it's stored in PyTorch's exploded-zip directory format (`data.pkl` + `data/0..147` + `byteorder`), which needs the full directory to deserialize. I reconstructed the directory from git and could not load it (PyTorch doesn't accept an on-disk exploded directory as a load target without re-zipping it with the matching internal layout) — attempt is logged, not forced further, since no metadata was recoverable from the earlier full-state-dict checkpoint either (see below). No config or log anywhere states what phase 1 was trained on. |
| Does any combined dataset containing PTB-XL (PhysioNet/CinC Challenge 2020 or 2021) appear anywhere as a training source? | **UNKNOWN — no evidence found either way** | Searched all non-data files for `CinC`, `Georgia`, `INCART`, `Challenge 202[01]`, `WFDB_`, `ptb-xl` (case-insensitive). Every match is either (a) this project's own later work explicitly rejecting PTB-XL as an *evaluation* corpus (`ptbxl_mapping.py`), or (b) unrelated test/doc text. No commit, config, or script references a combined challenge dataset as a training source. |
| Exact class names: first-degree AV block, LBBB, RBBB | **CONFIRMED** | Read directly from `classes.json` (45 trained classes) and `condition_names_snomed.csv` (64-condition vocabulary). First-degree block: `1AVB`. LBBB-equivalent: **`LFBBB`** ("left front bundle branch block" per the vocabulary file) — this is the *only* LBBB-family class actually trained; plain `LBBB` and `LBBBB` exist in the 64-condition vocabulary but are **not** among the 45 trained classes. RBBB: `RBBB`, present and trained. |
| Does it separate complete from incomplete RBBB? | **CONFIRMED: no** | The entire 64-condition vocabulary (`condition_names_snomed.csv`) has exactly one RBBB entry (`RBBB`, SNOMED 59118001). There is no incomplete-RBBB code in the vocabulary at all — this isn't a training choice, the distinction doesn't exist in the label space this model was built against. |
| One more flag found while checking the above | — | `condition_names_snomed.csv` assigns the **same SNOMED code (164909002)** to three different acronyms — `LBBB`, `LBBBB` ("left back bundle branch block"), and `LFBBB` ("left front bundle branch block"). This looks like an error in the source vocabulary file (these would normally be distinct concepts — e.g. fascicular blocks vs. complete LBBB). Not resolved here; flagged for Phase 4 if `LFBBB`-as-"LBBB" is ever revisited (it isn't used in this project, since LightV2 is excluded — see below). |
| Why was `ecgenius_v2/data/ptbxl_mapping.py` marked SUPERSEDED? | **CONFIRMED** (from its own docstring, read directly) | PTB-XL's SCP vocabulary has **no VF, VT, or Brugada codes at all**; its MI codes encode infarct *localization* not *acuity* (can't separate acute STEMI from old MI); and it has a single `2AVB` code (can't split Mobitz I/II). This made PTB-XL unusable for the old paper's safety-tier claims — a reason to avoid it as an *evaluation* corpus for that purpose, unrelated to whether LightV2 was *trained* on it. |
| Can the original Chapman train/val/test split be recovered? | **CONFIRMED: no, unrecoverable** | `data/processed/splits/{train,val,test}_ids.txt` were committed once, 0 bytes, never populated, in every commit that touches them. No seed, fold-assignment code, or backup location was found anywhere in git history. |
| Overall: "trained on Chapman-Shaoxing/Ningbo (PhysioNet ECG-Arrhythmia v1.0.0), never saw PTB-XL" | **DOCUMENTED ONLY** | Stated directly and specifically in `ecgenius_v2/data/physionet_fetch.py`'s docstring ("it is the corpus LightV2 was trained on") and consistent with the 45-class vocabulary matching Chapman's `#Dx` SNOMED codes via `condition_names_snomed.csv`. But this is a comment, not an executable artifact — the only training config with real content (`training/config.yaml`, 193 lines, commit `35af3b7`) describes a **different, never-built** architecture ("cnn_transformer" + AIIMS hospital data + wandb logging) that does not match the real checkpoint's actual architecture (seen in its tensors: a lead-attention + depthwise-separable-conv + TCN stack, nothing like a transformer) — that config is unrelated scaffolding for an abandoned sibling project, not LightV2's real training recipe, and no longer exists in the working tree. The live checkpoint itself (`lightv2_ft_fold0.pt`) is a bare `state_dict` (`OrderedDict` of tensors) with zero accompanying metadata — no dataset name, split, or args. |

## Verdict

**Step 1 does not pass.** The core claim — that LightV2 never saw PTB-XL — is
plausible and consistent with everything found, but every verification path
(training scripts, configs, logs, git history, checkpoint metadata) came back
empty, unrelated, or unrecoverable. Per Parth's rule ("only CONFIRMED passes"),
this is DOCUMENTED ONLY, not CONFIRMED.

**Consequence (per Parth's decision): LightV2 is not used in this project at all** —
not as the pilot classifier, not as a Phase 7 secondary model, and never tested on
Chapman. The main classifier is a new 1D ResNet trained only on PTB-XL (Phase 3).

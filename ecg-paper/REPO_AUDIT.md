# Repository audit — before making the repo public

Read-only, report-only. Nothing was deleted, moved, `.gitignore`d, or
otherwise changed as part of this audit. Checked: the full working tree
(`git ls-files`) and the full commit history (`git log --all`,
`git log --all --diff-filter=A --name-only`, `git log --all --format='%an %ae'`,
history-wide pattern search with `git log --all -S<pattern>`), across all of
`Measure-Twice-Diagnose-Once` (not just `ecg-paper/`).

## 1. Answer keys / ground truth not meant for public release

| File | Status | What it is |
|---|---|---|
| `results/38_cardiologist_review/ANSWER_KEY_do_not_share.json` | **Currently tracked** | 70 records: `ecg_id`, diagnosis, true label, model prediction/probability, `validated_by_human`. Explicitly named "do_not_share" by the project's own convention — meant to keep a blinded cardiologist review blinded. No patient-identifying data beyond PTB-XL's own de-identified `ecg_id`, but publishing it defeats the blinding it was built for. |
| `results/38_cardiologist_review/Answer_sheet.xlsx` | **Currently tracked** | Companion spreadsheet form of the same answer key. |
| `results/38_cardiologist_review/answer_form.csv` | **Currently tracked** | Same data, CSV form. |
| `scripts/41_answer_sheet_xlsx.py` | **Currently tracked** | The script that builds the two answer-sheet files above; the script itself is not sensitive, only its outputs. |

No other file name matching `answer|key|secret|credential|solution` was found, in the working tree or in history.

## 2. Secrets (API keys, tokens, passwords, credentials)

**None found.** Checked the working tree and the full history (including a
pickaxe search `git log --all -S<pattern>` for anything added and later
removed) for: `api_key`, `secret_key`, `password=`, `aws_secret`,
`AKIA[0-9A-Z]{16}` (AWS key pattern), `BEGIN RSA/OPENSSH/PRIVATE KEY`. No
`.env`, `.pem`, or `.key` file is tracked. Nothing matched in any commit,
present or historical.

## 3. Personal paths (reveal the author's local username/machine layout)

The absolute path `C:\Users\physi\...` is committed in several places.
(A broader grep also matched "physi**cal**", "physi**ologic**" and
"physi**onet**" in prose — those are substring false positives and are
**not** listed below.)

| File(s) | Count | What leaks |
|---|---|---|
| `kb/guidelines/chunks_meta.json` | 84 occurrences | Every one of the 79 guideline chunks carries a `source_path` field with the full local path the guideline `.md` was extracted from (e.g. `C:\Users\physi\ECGenius-Ontology-CDSS\ecgenius_v2\knowledge_base\diseases\AF\diagnostic.md`). |
| `kb/README.md` | 1 | States the `kb/` copy's provenance path directly. |
| `results/freeze/frozen-v1/manifest.json`, `frozen-v1.1/manifest.json`, `frozen-v1.2/manifest.json`, `rehearsal_f1to6/manifest.json` | 2–3 each | `input_checksums` entries record the absolute local path of each checksummed input (model weights, scripts) alongside its hash, e.g. `"path": "C:\\Users\\physi\\ecgenius-specialist-experts\\ecgenius-wp5\\results\\resunet_ludb_best.pt"`. |
| `scripts/03a_run_wave_model_folds1to8.py`, `27a_delineate_overcounted.py`, `31_final_test.py`, `34_predict_wave_model_folds.py`, `35_chapman_file_read_test.py`, `44_chapman_loader_test.py`, `45_chapman_scoring_path_test.py`, `46_chapman_measure_and_predict.py` | 8 scripts | Hardcoded absolute paths (to the sibling repos `ECGenius-Ontology-CDSS` and `ecgenius-specialist-experts`, and to local data) baked into source as literal string constants — these would also break for anyone else who clones the repo, independent of the privacy question. |
| `ecg-paper/main.log`, `results/03a_run.log`, `10_run.log`, `14_run.log`, `45_chapman_scoring_path_test/clean_test_run.log`, `_46_full_run.log`, `_46_full_run2.log`, `_46_resume_test.log`, `_46_resume_test2.log`, `_49_run.log`, `_profile.log` | 11 log files | Captured terminal output (tracebacks, deprecation warnings, MiKTeX/Python install paths) containing the full local path, including a Python package install path under `C:\Users\physi\AppData\...`. These are generated build/run logs, committed as an audit trail per the project's "make it repeatable" rule, not written for public consumption. |

## 4. Dataset copies

**None found.** `data/raw/` (PTB-XL, PTB-XL+, Chapman-Shaoxing, LUDB, QTDB)
has zero tracked files (`git ls-files data/raw` is empty), `/data/` is in
`.gitignore`, and `git log --all --diff-filter=A --name-only -- data/`
shows nothing was ever added under `data/` in any commit — not committed
and later removed, just never committed.

## 5. Guideline / SNOMED content (licensing concern — flagged, not judged)

| File(s) | What it is | Concern |
|---|---|---|
| `kb/guidelines/source/*.md` (7 files: ACC/AHA/ESC/HRS guideline extracts — chest pain 2021, ventricular arrhythmia/SCD 2006, AF 2023, bradycardia 2018, ECG standardization Part VI, ACLS 2020, pericardial disease 2015) | Full extracted text of 7 named society clinical-practice-guideline documents | These are copyrighted society publications (ACC/AHA/ESC/HRS). Freely readable on the societies' own sites is not the same as cleared for redistribution of extracted/republished text in a public repo. |
| `kb/guidelines/chunks_meta.json` | The 79 guideline chunks (text, section type, disease IDs, source) extracted from the above | Same concern — this is the machine-readable form of the same copyrighted text. |
| `kb/ontology/mappings.csv` | Maps each of the 35 ontology labels to its SNOMED-CT code, ICD-10 code, and source guideline | Contains SNOMED-CT codes (e.g. `49436004` for AF) directly. SNOMED-CT is licensed terminology with its own redistribution terms (affiliate-license / IHTSDO membership requirements in many jurisdictions); a handful of codes mapped to plain-English labels is a much lighter footprint than redistributing the terminology itself, but it is still SNOMED-CT content and worth a licensing check before the repo goes public. |
| `kb/ontology/rules_UNVALIDATED.csv`, `rules_v2_UNVALIDATED.csv` | Hand-authored clinical decision rules | Not a licensing issue, but `kb/README.md` itself already flags these as "reference only — no cardiologist has reviewed these" — worth keeping that caveat visible if the repo is public, so a reader doesn't mistake them for validated clinical guidance. |

This project's own `kb/README.md` already documents that all of `kb/` was
copied from `C:\Users\physi\ECGenius-Ontology-CDSS` on 2026-12-26 — i.e.
it originates outside this repo. Whatever terms governed redistribution
there apply here too; this audit does not have visibility into what those
terms were.

## 6. Model weights

**None found.** No `.pt`, `.pth`, `.hdf5`, `.h5`, `.ckpt`, `.onnx`, or
`.pkl` file is currently tracked, and none was ever added in the full
history (`git log --all --diff-filter=A --name-only` for those
extensions returns nothing). `.gitignore` excludes `*.pt` and `*.npy`.
The Ribeiro `.hdf5` model, the wave-delineation model's `.pt`, and the
ResNet checkpoint are all referenced by path in scripts/manifests
(Section 3 above) but their weight files themselves were never committed.

## 7. Teammate's work

**None found.** `git log --all --format='%an <%ae>' | sort -u` returns a
single author across the entire history: `Yash Ghule <ghuleyash26@gmail.com>`.
No other name or email appears in any commit. "Parth" is mentioned by
name repeatedly in `PAPER_NOTES.md` and `CLAUDE.md` as a human
collaborator/reviewer (go-ahead decisions, review feedback), but no file
or commit anywhere in the repository is authored by, or otherwise
identifiable as, Parth's own work — only the user's own notes about
conversations with Parth.

## Summary for the public-repo decision

Real findings, in order of what most needs attention before this repo is
public:

1. **The answer key (Section 1)** — defeats the point of a blinded
   review if published; the clearest "don't publish this" item.
2. **Guideline/SNOMED content (Section 5)** — a licensing question this
   audit can flag but not resolve; worth a deliberate decision (keep
   private, seek permission, or strip/replace with citations only)
   rather than publishing by default.
3. **Personal paths (Section 3)** — mostly a minor information leak
   (reveals the author's Windows username and local folder layout) and,
   separately, a portability bug (hardcoded paths that won't work on
   anyone else's machine) — worth cleaning up for usability even apart
   from privacy.
4. Dataset copies, model weights, secrets, and teammate's work: **none
   found** — these categories are clean.

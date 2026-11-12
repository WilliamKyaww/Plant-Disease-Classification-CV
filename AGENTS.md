# Agent Instructions

## Project

- **Name:** Evaluating Cross-Dataset Generalisation of CNNs and Vision
  Transformers for Crop Leaf Disease Classification
- **Purpose:** Final-year BSc dissertation (Loughborough University, module
  COC257, Part C). It measures how far image classifiers trained on controlled
  PlantVillage photographs fall when tested on images from other sources, tests
  methods for narrowing that gap, and compares the result with a pretrained
  vision-language model.
- **Owner:** William Kyaw (author of the dissertation; decisions are his).
- **Stage:** Protocol v2 set-up. The historical benchmark (protocol v1) is
  complete and frozen; no v2 experiment has been run yet.
- **Deadlines:** January deliverable 13 January 2027; final report 28 April 2027
  (see `Documentation/planning/roadmap.md`).

This is a research repository. The contribution is a careful empirical
comparison, not a new architecture and not a product. A separate product model
(EfficientNet-B0, seed 44) was exported from this repository for the Verdanta
Mobile App; it is not dissertation evidence.

## Source-of-truth order

1. The owner's current request.
2. This file.
3. `STATE.md` and accepted entries in `DECISIONS.md`.
4. `Documentation/research/requirements.md` and `protocol.md`.
5. `README.md`, `context/project-context.md`, and the older plans, phase
   records and reviews under `Documentation/`.

Plans describe intent. Source code, tests, manifests and saved run records
describe reality. When they disagree, say so; do not quietly pick one.

## Required orientation

Before changing anything:

1. Read `STATE.md`, `BACKLOG.md`, `EVIDENCE.md` and `DECISIONS.md`.
2. Read the relevant part of `Documentation/research/protocol.md`.
3. Inspect the working tree (`git status`) and the code you will touch. The
   tree is often dirty; preserve the owner's uncommitted changes.
4. Confirm scope, acceptance check and risk for the task.

## Research integrity rules

These override convenience.

1. **Historical evidence is immutable.** Never edit, regenerate or overwrite
   `CSV/plantvillage_*.csv`, `results/split_manifests/`, `results/phase2/`,
   `results/integrity_reports/` or anything a saved run record points to.
   Corrections go into a new protocol version with the reason recorded.
2. **Splits are frozen.** A new split is a new version folder under
   `manifests/`. Do not run `src.prepare_splits` or `run_phase1.bat` casually:
   they rewrite the v1 files.
3. **Checkpoint identity matters.** Never bypass the hash guard in
   `src/phase2_error_analysis.py`, and never present newly trained weights as the
   historical checkpoints. None of the 12 historical checkpoints is available.
4. **External test data never drives a choice.** No fitting, checkpoint
   selection, hyperparameter tuning, prompt writing or exclusion decision may use
   PlantDoc, Field-PV or any other external test set. Exclusion rules are written
   down before models are compared.
5. **Keep regimes separate** in code and in claims: in-distribution,
   source-only cross-dataset, added field training data, domain adaptation,
   test-time adaptation, and zero-shot or few-shot vision-language models.
6. **Compare like with like.** A source-to-external gap is only reported on a
   matched label set with a stated prediction space.
7. **Smoke runs are not results.** They use separate identifiers and output
   folders and never overwrite benchmark artefacts.
8. **Label the status of every claim:** proposed, accepted, implemented, or
   executed. Never report a result from a configuration that has only been
   written.
9. **Sources.** Record how far each source was read (full text, abstract only,
   code inspected, unverified). Prefer recent, peer-reviewed work; flag
   preprints. Do not invent details of a paper that could not be read.
10. **The owner must be able to defend the work.** Explain significant changes
    in plain language, and record AI assistance in the journal.

## Workspace boundaries

| Location | Permission |
| --- | --- |
| This repository | Read and write |
| `C:\Users\willi\Documents\University\Dissertation` | Read only (notes, module requirements) |
| `C:\Users\willi\Documents\Verdanta\Blank Repo` | Read only (workflow reference) |
| `C:\Users\willi\Documents\Verdanta\Documents\Engineering Tooling` | Read only (tooling reference) |
| Any other Verdanta project | Do not touch |

## Project conventions

- **Environment:** use `.venv\Scripts\python.exe` (Python 3.13; pins in
  `requirements.txt`). The laptop has no GPU and little free disk: training runs
  on Colab or Kaggle, and external datasets and checkpoints stay off the laptop.
- **Code:** `src/` holds all logic; notebooks under `Google Colab/` are thin
  entry points that call it. New protocol-v2 code sits beside the v1 modules;
  v1 modules are changed only to fix defects that do not alter recorded results.
- **Tests:** `.venv\Scripts\python.exe -B -m unittest discover -s tests`. Add
  tests for failure modes that would corrupt evidence (leakage, class-index
  mismatch, wrong checkpoint, test-time augmentation, metric aggregation).
- **Data:** images are never committed. Tracked metadata lives in `manifests/`
  with LF line endings and recorded hashes.
- **Language:** British English. Plain wording; no unsupported claims.

## Documentation workflow

| File | Holds |
| --- | --- |
| `STATE.md` | What is authorised and active now, blockers, and the next action |
| `BACKLOG.md` | Prioritised incomplete work |
| `DECISIONS.md` | Decisions with context and alternatives; superseded, not rewritten |
| `EVIDENCE.md` | What verifiably exists: tested capabilities, datasets, executed experiments (the role `FEATURES.md` plays in other Verdanta repositories) |
| `Documentation/research/requirements.md` | Problem, aim, objectives, questions, scope |
| `Documentation/research/protocol.md` | The experimental protocol and its status |
| `Documentation/research/datasets.md` | Dataset register, licences, class mapping |
| `Documentation/research/papers/` | One note per influential paper; `references.bib` beside them |
| `Documentation/planning/roadmap.md` | Milestones against the module deadlines |
| `Documentation/journal/YYYY-MM-DD.md` | Project diary: outcomes, evidence, decisions, AI assistance |
| `Documentation/reviews/` | Durable independent findings |
| `Documentation/plans/`, `phase1/`–`phase3/`, `archive/`, `docs/`, `context/` | Superseded plans, phase records and the October 2026 handover, kept as history (a move under `Documentation/history/` is proposed in `STATE.md`) |

Do not create documentation churn for trivial changes, and do not add a document
when an existing one has the responsibility.

## Completion expectations

After a task: run the relevant checks; review the diff; update `STATE.md`,
`BACKLOG.md`, `EVIDENCE.md` and the journal where they genuinely changed; then
report changed files, commands run with their outcomes, remaining limitations and
the next action.

## Git and release safety

- Leave changes uncommitted for review unless the owner asks for a Git action.
  Editing approval is not approval to commit, push or rewrite history.
- Never commit datasets, model weights, publisher PDFs or secrets. Never force
  push.
- Use Conventional Commits and British English when a commit is requested.

## Data, licensing and privacy

- Record the licence and original source of every dataset in
  `Documentation/research/datasets.md` before using it.
- PlantWild is CC BY-NC-ND 4.0: research use only; nothing derived from it may
  reach the product work.
- Publisher PDFs live in `Documentation/research/papers/pdf/` (ignored by Git).
- No personal data belongs in this repository. Do not copy the owner's student
  identifier, forms or CV into tracked files.
- The `statistical-analysis` skill under `.claude/skills/` is local and excluded
  from Git. Treat any citation it proposes as a suggestion for the owner.

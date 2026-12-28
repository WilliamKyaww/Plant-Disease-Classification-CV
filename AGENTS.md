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
- **Stage:** Protocol v2. The historical benchmark (protocol v1) is complete and
  frozen; no v2 experiment has been run yet. The active phase is named in
  `STATE.md`.
- **Deadlines:** January deliverable 13 January 2027; final report 28 April 2027
  (see `docs/planning/roadmap.md`).

This is a research repository. The contribution is a careful empirical
comparison, not a new architecture and not a product. A separate product model
(EfficientNet-B0, seed 44) was exported from this repository for the Verdanta
Mobile App; it is not dissertation evidence.

## Source-of-truth order

1. The owner's current request.
2. This file.
3. `STATE.md` and accepted entries in `DECISIONS.md`.
4. `docs/research/requirements.md` and `docs/research/protocol.md`, then the
   active phase checklist in `docs/checklists/`.
5. `README.md` and everything under `docs/history/`.

Plans describe intent. Source code, tests, manifests and saved run records
describe reality. When they disagree, say so; do not quietly pick one.

## Required orientation

Before changing anything:

1. Read `STATE.md`, the active phase checklist, `EVIDENCE.md` and
   `DECISIONS.md`.
2. Read the relevant part of `docs/research/protocol.md`.
3. Inspect the working tree (`git status`) and the code you will touch.
   Preserve the owner's uncommitted changes.
4. Confirm scope, acceptance check and risk for the task.

## Research integrity rules

These override convenience.

1. **Historical evidence is immutable.** Never edit, regenerate or overwrite
   `CSV/plantvillage_*.csv`, `results/split_manifests/`, `results/phase2/`,
   `results/integrity_reports/` or anything a saved run record points to.
   Corrections go into a new protocol version with the reason recorded.
2. **Splits are frozen.** A new split is a new version folder under
   `manifests/`. Do not run `src.prepare_splits` or `run_phase1.bat`: they
   rewrite the v1 files.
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
| `C:\Users\willi\Documents\University\Dissertation` | Read; write only inside its `Agent Notes\` subfolder (see "Owner's notes outside the repository") |
| `C:\Users\willi\Documents\University\.nexus` (the owner's Nexus workspace) | Change only the "Dissertation development" board (key `DD`) and its cards, through `tools/nexus_board.py`; never another board's cards or any other file there |
| `C:\Users\willi\Documents\GitHub\Cool Projects\Kiro-Nexus-post-hackathon` (Nexus source) | Read only: reference for the board file format |
| `C:\Users\willi\Documents\Verdanta\Blank Repo` | Read only (workflow reference) |
| `C:\Users\willi\Documents\Verdanta\Documents\Engineering Tooling` | Read only (tooling reference) |
| Other projects the owner names as a reference | Read only, for that request |
| Any other Verdanta project | Do not touch |

## Project conventions

- **Environment:** use `.venv\Scripts\python.exe` (Python 3.13; pins in
  `requirements.txt`). The laptop has no GPU and little free disk.
- **Compute:** free tiers only (DEC-008). Training runs on Kaggle, with Colab as
  the secondary route. External datasets and checkpoints stay off the laptop.
  Code must run unchanged on Kaggle, Colab and locally: no hard-coded platform
  paths in `src/`.
- **Code:** `src/` holds all logic; notebooks are thin entry points that call
  it. New protocol-v2 code sits beside the v1 modules; v1 modules are changed
  only to fix defects that do not alter recorded results.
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
| `docs/checklists/phase-NN-name.md` | The granular tasks of each phase: the task source of truth |
| `BACKLOG.md` | Work that belongs to no phase yet: deferred items, technical debt, open questions |
| `DECISIONS.md` | Decisions with context and alternatives; superseded, not rewritten |
| `EVIDENCE.md` | What verifiably exists: tested capabilities, datasets, executed experiments (the role `FEATURES.md` plays in other Verdanta repositories) |
| `docs/research/requirements.md` | Problem, aim, objectives, questions, scope |
| `docs/research/protocol.md` | The experimental protocol and its status |
| `docs/research/datasets.md` | Dataset register, licences, class mapping |
| `docs/research/papers/` | One note per influential paper; `references.bib` beside them |
| `docs/planning/roadmap.md` | Phases against the module deadlines; chapter map |
| `docs/journal/YYYY-MM-DD.md` | Project diary: outcomes, evidence, decisions, AI assistance |
| `docs/reviews/` | Durable independent findings |
| `docs/history/` | Superseded plans, phase records and the October 2026 handover; not current |
| `docs/reference/` | Local-only material, ignored by Git (module documents, past reports) |

### Words the owner uses

- **"My notes" or "my personal notes"**: the owner's Dissertation folder,
  `C:\Users\willi\Documents\University\Dissertation\`. Everything agents write
  there goes in its `Agent Notes\` subfolder; the files outside it are the
  owner's own (meeting notes, brief, drafts, module documents) and are not
  edited unless he asks.
- **"Docs" or "repo docs"**: this repository's `docs/` folder and its root
  Markdown files (`AGENTS.md`, `STATE.md`, `BACKLOG.md`, `DECISIONS.md`,
  `EVIDENCE.md`, `README.md`, `CLAUDE.md`).
- When he asks for something to be "written down" without saying where, put it
  in both: the plain-language version in his notes, the research record in the
  repo docs.
- **Chat replies:** he often asks several things in one message. Answer each
  topic in its own section, separated by a `---` line, in the order he asked.
- **Names that stay as they are** (owner, 2026-12-12): the local folder keeps
  its old name, `Plant Disease Detection CV`, and the Kaggle kernels and
  datasets keep the `pdd-` prefix (from the old title). Do not rename them.
  The project is classification; "detection" appears only in published paper
  titles and where it means object detection.

### Owner's notes outside the repository

The owner keeps plain-language notes for supervisor meetings and report writing
in `C:\Users\willi\Documents\University\Dissertation\Agent Notes\` (paths below
are relative to it). At the end of every working session, if that folder is
reachable:

- update `Progress Summary.md` and `Progress Extended.md`: add the session under
  its own dated heading below a `---` divider, so each session's work stays
  visible, and refresh the status table and next steps at the top;
- update `To-Do.md` (the owner's own tasks and decisions, with `[ ]`, `[~]`,
  `[x]`): tick what the owner has done, add new decisions or tasks only the
  owner can do;
- when a run's results are scored, write or update a plain-language results
  note under `Results/` (for example `Results/C0 Baseline Results.md`),
  including errors and their likely causes;
- regenerate `Results/All Results.html` (every condition, model, seed and
  measurement, with click-to-open seed rows) whenever anything under
  `results/v2/` is added or changes:
  `.venv\Scripts\python.exe -m src.results_html --out "<Agent Notes>\Results\All Results.html"`.
  New result types (a new condition, test or analysis) get a section in
  `src/results_html.py` in the same change;
- regenerate the methodology diagram (`docs/figures/methodology_diagram.py`)
  when the plan or status changes, and copy it to `Methodology Diagram/`;
- add new terms to `Glossary.md` and new likely questions to `Supervisor FAQ.md`
  when a session introduces a method, metric or decision the owner may be asked
  about;
- add a point to `Key Findings.md` whenever a result, a literature finding or
  an explanation is worth remembering for the report or a meeting;
- keep `Literature/` to one note per paper, listed in `Literature/README.md`;
- keep `Experiment Notes/Kaggle Runs.md` current after every Kaggle launch;
- keep `Dataset Notes/External Test Sets.md` identical to
  `docs/research/external-test-sets.md`, and `Experiment Notes/Compute and Run
  Times.md` identical to `docs/research/compute-and-run-times.md`, after any
  change to either.

Write these for the owner to read: plain words, numbers with their meaning
(for example `3e-4 = 0.0003`), no unexplained jargon. They are notes, not report
text.

### Local helper scripts

`tools/` is ignored by Git and holds reusable helpers (see `tools/README.md`).
After every Kaggle launch, start a watcher with `tools/start_watch.ps1` so the
owner gets a pop-up when the run ends, and tell the owner the kernel's web
address and version.

**Nexus board.** The owner follows the project on his Nexus board
"Dissertation development" (key `DD`, in `C:\Users\willi\Documents\University\.nexus`).
Nexus has live updates on, so changes show at once. Keep it current in the
same session as the work: move a card when work starts (`in_progress`), is
launched on Kaggle (`running`), needs the owner (`waiting`) or is finished
and verified (`done`); tick checklist items; add a card for new work, a new
decision or a new owner task; put the key numbers in the description when a
result is scored. Use only `tools/nexus_board.py` (it validates against the
Nexus schema, writes atomically, keeps other boards byte-for-byte and refuses
to write if Nexus changed the file meanwhile). Never edit other boards'
cards; the owner's own deadline cards are on his "Dissertation" board (DIS). Log every Kaggle session, including failed ones, with its
start and end times, training time and quota used in
`docs/research/compute-and-run-times.md` (and its copy in the owner's notes).
Kaggle's weekly GPU quota resets at about midnight between Friday and
Saturday, UK time (observed 12 December 2026; the settings page shows the
exact countdown). A session still running at the reset carries on and uses the
new week's quota, so a long run may be started late in the week if it is
still running when the old hours run out. Quota is charged per session, not
per GPU. Reuse and improve these scripts instead of writing
one-off copies.

### Checklists

Use exactly these marks, as in `docs/checklists/README.md`:

- `[ ]` not started;
- `[~]` partly done, followed by an indented `Remaining:` line;
- `[x]` done and verified, with the evidence written after the task.

Code existing is not enough for `[x]`. Never tick a future item because it is
planned. Task identifiers (`<phase>.<nn>`) are never reused. When scope changes,
edit the checklist in the same change and say why in the journal.

Do not create documentation churn for trivial changes, and do not add a document
when an existing one has the responsibility.

## Completion expectations

After a task: run the relevant checks; review the diff; update the phase
checklist, `STATE.md`, `EVIDENCE.md` and the journal where they genuinely
changed; then report changed files, commands run with their outcomes, remaining
limitations, the next action and a proposed commit message.

## Git and release safety

- Commit and push routine work to `main` without asking, once the relevant
  checks pass (owner, 2026-12-10). One coherent change per commit; report the
  commits in the session summary.
- Launch Kaggle GPU runs without asking when they belong to the agreed plan
  (phase checklists, accepted decisions) and fit the free weekly quota. Record
  every launch in the journal.
- Ask the owner first before deleting files or Kaggle resources, spending
  money, changing the plan or scope, adding tools or connectors, force pushing
  or rewriting history.
- Commit messages use Conventional Commits and British English, and carry **no
  `Co-Authored-By` trailer** (owner's instruction, 2026-11-12). AI assistance is
  recorded in the journal instead.
- Never commit datasets, model weights, publisher PDFs or secrets. Never force
  push.

## Data, licensing and privacy

- Record the licence and original source of every dataset in
  `docs/research/datasets.md` before using it.
- PlantWild is CC BY-NC-ND 4.0: research use only; nothing derived from it may
  reach the product work.
- Publisher PDFs live in `docs/research/papers/pdf/` (ignored by Git).
- The repository is public. No personal data belongs in tracked files: do not
  copy the owner's student identifier, forms or CV into them.
- The `statistical-analysis` skill under `.claude/skills/` is local and excluded
  from Git. Treat any citation it proposes as a suggestion for the owner.

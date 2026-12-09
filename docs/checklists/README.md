# Phase Checklists

The work is split into phases. Each phase has one checklist file, and the
checklists are the source of truth for tasks. `STATE.md` says which phase is
active; `docs/planning/roadmap.md` gives the dates.

## Status marks (exactly these)

| Mark | Meaning |
| --- | --- |
| `[ ]` | Not started |
| `[~]` | Partly done. It must be followed by an indented `Remaining:` line saying what is left. |
| `[x]` | Done and verified: implemented, checked by a test or a named inspection, and recorded where it belongs |

```markdown
- [ ] **2.05** Training runner with a fixed-epoch schedule
- [~] **1.11** Cross-dataset duplicate screening
  - Remaining: PlantDoc against Field-PV; PlantVillage against both is done.
- [x] **1.03** Build and freeze split v2. Evidence: `manifests/plantvillage/splits/v2/`, 11 tests.
```

## Rules

1. Code existing is not enough for `[x]`. The task's test or check must pass, and
   the evidence is written after the task.
2. A task that runs experiments is `[x]` only when its run records exist and
   `EVIDENCE.md` lists them.
3. Never tick a future item because it is planned.
4. Task identifiers are `<phase>.<nn>` and are never reused. A withdrawn task is
   struck through with its reason.
5. If scope changes, edit the checklist in the same change and say why in the
   journal. A change of protocol also needs an entry in `DECISIONS.md`.
6. A phase is complete only when every required task and every gate item is
   `[x]`. Tasks marked *(optional)* may stay open; they then move to
   `BACKLOG.md`.
7. Each phase states its dependencies. Work on a phase does not start before
   they are met, unless `DECISIONS.md` records the exception.

## Gate procedure

1. Every required task is `[x]`.
2. The test suite passes: `.venv\Scripts\python.exe -B -m unittest discover -s tests`.
3. `EVIDENCE.md`, `STATE.md` and the journal reflect what changed.
4. Historical artefacts are unchanged (`tests/test_split_v2_frozen.py` checks
   split v1).
5. A commit message is proposed; the owner commits.

## Phases

| Phase | Scope | Depends on | Target | Status |
| --- | --- | --- | --- | --- |
| [00](phase-00-audit-and-plan.md) | Audit of the repository, research, agreed plan | | 12 November 2026 | Complete |
| [01](phase-01-data-foundation.md) | Leaf-grouped source split; frozen, mapped, de-duplicated external test sets | 00 | End of November 2026 | In progress |
| [02](phase-02-pipeline.md) | Protocol-v2 training and evaluation code, proven by a smoke run | 01 (split v2) | Early December 2026 | Not started |
| [03](phase-03-baselines.md) | Plain fine-tuning (C0) on all models; the first measured gap | 01, 02 | Before 20 December 2026 | Not started |
| [04](phase-04-january-deliverable.md) | Table of contents, technical chapter, revised workplan | 01; 03 as far as complete | 13 January 2027, 11:00 | Not started |
| [05](phase-05-methods.md) | Conditions C1 to C3 and the component ablation | 03 | End of February 2027 | Not started |
| [06](phase-06-comparison-and-analysis.md) | Vision-language comparison, statistics, calibration, uncertainty, attribution | 03; 05 for the full analysis | Mid March 2027 | Not started |
| [07](phase-07-optional-extensions.md) | At most one or two optional experiments | 05, 06 | March 2027 | Not started |
| [08](phase-08-report.md) | Report, code package, submission | 06 | 28 April 2027, 11:00 | Not started |

Phase 04 is writing and runs alongside phases 02 and 03.

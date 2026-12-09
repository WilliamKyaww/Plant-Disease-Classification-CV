# Phase 00: Audit and Plan

**Status:** Complete (12 November 2026).

## Objective

Establish what exists and what can be trusted, research the options, and agree a
defensible direction before changing anything.

## Dependencies

None.

## Tasks

### Audit

- [x] **0.01** Verify the workspace paths, Git state and existing instructions.
      Evidence: `docs/journal/2026-11-11.md`.
- [x] **0.02** Inventory and read the source, tests, notebooks, run records and
      documentation. Evidence: `EVIDENCE.md`.
- [x] **0.03** Match the historical run records to checkpoints by hash.
      Evidence: none of the 12 is available (`EVIDENCE.md`, H-P2 limits).
- [x] **0.04** Measure duplicates and same-leaf leakage in split v1.
      Evidence: 2,444 of 3,096 test images share a leaf with training.
- [x] **0.05** Search the owner's Drive folders for historical checkpoints.
      Evidence: not present (`docs/journal/2026-11-11.md`).

### Requirements

- [x] **0.06** Read the dissertation notes, module requirements and the signed
      project brief. Evidence: `docs/research/requirements.md`.

### Research

- [x] **0.07** Verify candidate datasets from their original releases: counts,
      classes, licences, collection. Evidence: `docs/research/datasets.md`.
- [x] **0.08** Read the primary paper in full and inspect its released code.
      Evidence: `docs/research/papers/gui2021-fpdr.md`.
- [x] **0.09** Shortlist methods with reasons to reject the alternatives.
      Evidence: `DECISIONS.md` (DEC-005, DEC-011).

### Decisions

- [x] **0.10** Scope, split, architectures, datasets and evaluation rules agreed.
      Evidence: DEC-001 to DEC-007.
- [x] **0.11** Condition ladder, uncertainty method and compute route agreed.
      Evidence: DEC-008, DEC-011, DEC-012.

### Workflow

- [x] **0.12** Adopt the documentation workflow; restructure `docs/`; create
      phase checklists. Evidence: DEC-009, DEC-013; this folder.
- [x] **0.13** Review the tooling reference; decide on additions.
      Evidence: nothing added; `statistical-analysis` already installed locally.

## Gate

- [x] All tasks `[x]`.
- [x] Tests pass (39, including the documentation link checks).
- [x] `EVIDENCE.md`, `STATE.md` and the journal updated.

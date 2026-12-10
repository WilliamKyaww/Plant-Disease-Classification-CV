# Phase 03: Baselines (C0)

**Status:** Not started. **Target:** before 20 December 2026.

## Objective

Plain fine-tuning of the four core models and the reference model on split v2,
evaluated on PlantVillage and the external test sets: the first measured gap.

## Why it exists

It answers RQ1 (how large is the drop) and gives the first answer to RQ2 (do the
transformers lose less). Every later condition is compared with it.

## Dependencies

Phases 01 and 02 complete.

## Tasks

### Before any run

- [x] **3.01** Fix the remaining protocol numbers in `docs/research/protocol.md`
      and mark them Accepted: epochs, learning-rate values, weight decay,
      minimum class support, bootstrap settings.
- [x] **3.02** Learning-rate check: three values per model, seed 41, C0 recipe,
      chosen on PlantVillage validation loss. Record the runs and the choice.
      External sets are not evaluated in this step.

### Runs (seeds 41, 42, 43)

- [x] **3.03** ResNet50.
- [x] **3.04** ConvNeXt-Tiny.
- [x] **3.05** ViT-Small/16.
- [x] **3.06** Swin-Tiny.
- [x] **3.07** EfficientNet-B0 (reference).

### Evaluation

- [x] **3.08** Evaluate every run on the PlantVillage v2 test partition,
      PlantDoc and Field-PV (and the potato sets if they passed phase 01).
- [~] **3.09** Gap table per model with intervals, on matched classes, for the
      15-way and restricted prediction spaces.
      Evidence: run C0-1 (`EVIDENCE.md`), `results/v2/c0/`.
  - Remaining: intervals were computed with 2,000 resamples for a first look;
    rerun with the protocol's 10,000, and add the paired comparisons (transformer
    pair against CNN pair) with Holm correction.
- [x] **3.10** Per-class tables and confusion matrices per evaluation set.
- [x] **3.11** Checks: split and manifest hashes in every run record; no
      external data used before 3.08; checkpoint hashes match the saved outputs.

### Records

- [x] **3.12** Estimated against actual GPU hours recorded.
- [x] **3.13** `EVIDENCE.md` lists the 15 runs and the result tables. Evidence: run C0-1 (`EVIDENCE.md`), `results/v2/c0/`.

## Acceptance criteria

- [ ] 15 complete run records with checkpoints and per-image outputs.
- [ ] Each reported gap states its class set, prediction space and interval.
- [ ] Results are reported whatever their direction.

## Gate

- [ ] All tasks `[x]`.
- [ ] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

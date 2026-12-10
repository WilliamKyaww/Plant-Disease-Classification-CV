# Phase 05: Methods (C1 to C3)

**Status:** In progress (C1 transform built; C1 runs queued 2026-12-10).

## Objective

Implement the four methods of Gui et al. (2021), adapted where needed for the
transformers, and run the condition ladder of DEC-011 on all four core models.

## Why it exists

It answers RQ3: which changes narrow the gap, and whether the answer differs
between CNNs and transformers. It delivers objective 4 of the project brief.

## Dependencies

Phase 03 complete (C0 is the bottom rung).

## Tasks

### Design (before any code)

- [ ] **5.01** Design note with exact definitions for each method and
      architecture, every difference from the paper and from its released code,
      and the fixed hyperparameters taken from the paper. Agreed by the owner.
      It must state, for the transformers, which features feed the species head
      and how the orthogonal constraint is computed on signed token features.

### Assets

- [ ] **5.02** Leaf masks from the upstream segmented images for the 15 classes:
      fetched off-laptop, matched to local file names, interior holes filled,
      hashes recorded.
- [ ] **5.03** Mask quality check on a sample chosen by rule: lesions are kept
      and the mask covers the leaf. Record the result.
- [ ] **5.04** Background image set from a source independent of every test set;
      licence recorded; files frozen with hashes.

### Implementation (each with tests)

- [x] **5.05** C1 transform: rotation, random greyscale, colour jitter. Evidence:
      `src/transforms_v2.py::train_transform_c1`, values from the authors' code
      (FPDR `dataload/base_aug.py`); test in `tests/test_transforms_v2.py`.
- [ ] **5.06** Background replacement transform.
- [ ] **5.07** Leaf resizing transform, following the paper's description.
- [ ] **5.08** Auxiliary species head for each of the four architectures.
- [ ] **5.09** Channel orthogonal constraint for CNN and transformer features;
      test against a small example computed by hand.

### Runs (four core models, seeds 41 to 43)

- [ ] **5.10** C1: basic augmentation (12 runs).
- [ ] **5.11** C2: C1 plus background replacement and leaf resizing (12 runs).
- [ ] **5.12** Ablation on ResNet50 and ViT-Small: background replacement only;
      leaf resizing only (12 runs).
- [ ] **5.13** C3: C2 plus species head and orthogonal constraint (12 runs).
- [ ] **5.14** *(optional)* Species head only and orthogonal constraint only on
      ResNet50 and ViT-Small (12 runs).

### Evaluation

- [ ] **5.15** Evaluate every run on all evaluation sets.
- [ ] **5.16** Ladder tables: each rung against the one below, per external set
      and per model, with paired intervals.
- [ ] **5.17** `EVIDENCE.md` lists the runs and tables.

## If compute or time runs short

Reduce in this order, recording the change in `DECISIONS.md`: drop 5.14; run
5.13 on ResNet50 and ViT-Small only; drop 5.12.

## Acceptance criteria

- [ ] No hyperparameter of any method was chosen using an external test set.
- [ ] Each rung is reported whatever its direction.
- [ ] The report can state what each comparison identifies and what it does not.

## Gate

- [ ] All required tasks `[x]`.
- [ ] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

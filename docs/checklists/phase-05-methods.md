# Phase 05: Methods (C1 to C3)

**Status:** In progress (C1 complete 2026-12-10; C2 complete 2026-12-11;
ablation complete 2026-12-12, four models 2026-12-27; C3 complete
2026-12-28; task 5.14 next).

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

- [x] **5.01** Design note with exact definitions for each method and
      architecture, every difference from the paper and from its released code,
      and the fixed hyperparameters taken from the paper. Agreed by the owner.
      It must state, for the transformers, which features feed the species head
      and how the orthogonal constraint is computed on signed token features.
      Evidence: C2 in `docs/research/c2-design.md`; C3 in
      `docs/research/c3-design.md` version 2, after the independent review
      `docs/reviews/2026-12-12-c3-design-astra.md`; owner's decisions recorded as
      DEC-016 (dated 15 December, recorded 27 December 2026), protocol section 8.

### Assets

- [x] **5.02** Leaf masks from the upstream segmented images for the 15 classes:
      fetched off-laptop, matched to local file names, interior holes filled,
      hashes recorded.
      Evidence: `manifests/plantvillage/leaf_masks/v1/masks.csv`; 20,275 of 20,462 pass; private dataset `pdd-leaf-masks-v1`.
- [ ] **5.03** Mask quality check on a sample chosen by rule: lesions are kept
      and the mask covers the leaf. Record the result. Made thorough by 5.18 to
      5.22 (supervisor, 10 December: "how good is the background removal, what
      if the background is a similar colour").
- [x] **5.04** Background image set from a source independent of every test set;
      licence recorded; files frozen with hashes.

### Implementation (each with tests)

      Evidence: `manifests/backgrounds/v1/manifest.csv`; 178 public-domain and CC0 Commons photos (123 train, 55 stress); private dataset `pdd-backgrounds-v1`.
- [x] **5.05** C1 transform: rotation, random greyscale, colour jitter. Evidence:
      `src/transforms_v2.py::train_transform_c1`, values from the authors' code
      (FPDR `dataload/base_aug.py`); test in `tests/test_transforms_v2.py`.
- [x] **5.06** Background replacement transform. Evidence: `src/leaf_aug.py`
      (`BackgroundReplace`), tests in `tests/test_leaf_aug.py`; used in run C2-1.
- [x] **5.07** Leaf resizing transform, following the paper's description.
      Evidence: `src/leaf_aug.py` (`LeafResize`), tests in `tests/test_leaf_aug.py`; used in run C2-1.
- [x] **5.08** Auxiliary species head for each of the four architectures.
      Evidence: `src/c3.py` (`C3Model`, `C3Objective`), `src/train_v2.py`;
      `tests/test_c3.py`, `tests/test_train_c3.py`; run on the GPU for all four
      models in smoke run S-C3 (`EVIDENCE.md`).
- [x] **5.09** Channel orthogonal constraint for CNN and transformer features;
      test against a small example computed by hand.
      Evidence: `src/c3.py` (`coc_loss`, `coc_diagnostics`);
      `tests/test_c3.py::TestOrthogonalLossByHand` and `TestOrthogonalLossIdentity`;
      smoke run S-C3.

### Runs (four core models, seeds 41 to 43)

- [x] **5.10** C1: basic augmentation (12 runs). Evidence: run C1-1 in `EVIDENCE.md`;
      `results/v2/c1/`.
- [x] **5.11** C2: C1 plus background replacement and leaf resizing (12 runs).
      Evidence: run C2-1 in `EVIDENCE.md`; `results/v2/c2/`.
- [x] **5.12** Ablation on ResNet50 and ViT-Small: background replacement only;
      leaf resizing only (12 runs). Evidence: run AB-1 in `EVIDENCE.md`;
      `results/v2/ablation/`.
- [x] **5.23** Ablation extended to ConvNeXt-Tiny and Swin-Tiny (12 runs) and the
      robustness test of their ablation models (DEC-011 amendment, 2026-12-15).
      Evidence: runs AB-1 and R-AB (four models) in `EVIDENCE.md`;
      `results/v2/ablation/four_models/`, `results/v2/robustness/ablation/four_models/`
      (training kernel version 8, robustness kernel version 5).
- [x] **5.13** C3: C2 plus species head and orthogonal constraint (12 runs).
      Evidence: run C3-1 in `EVIDENCE.md` (training versions 10 and 11);
      `results/v2/c3/`; checkpoints in `pdd-c3-checkpoints`.
- [ ] **5.14** Species head only and orthogonal constraint only, each on C2, on
      all four models, seeds 41 to 43 (24 runs). Rule fixed before any C3 result
      (DEC-016): run whatever C3 shows, as quota allows; still the first item
      dropped if compute runs short. Changed on 27 December from "optional, on
      ResNet50 and ViT-Small (12 runs)".

### Evaluation

- [ ] **5.15** Evaluate every run on all evaluation sets.
- [ ] **5.16** Ladder tables: each rung against the one below, per external set
      and per model, with paired intervals.
- [ ] **5.17** `EVIDENCE.md` lists the runs and tables.

### Background-mask evaluation (supervisor's request, 10 December)

Method described in the January deliverable; results in the final report.

- [ ] **5.18** Reference masks: a sample of PlantVillage images chosen by a
      written rule before looking (proposed: 10 per class, 150 images,
      stratified by capture series), outlined by hand in a free annotation tool
      (for example CVAT or Label Studio). Time per mask recorded.
- [ ] **5.19** Mask accuracy against the reference: intersection over union,
      Dice, boundary F-score, per class; lesion retention (share of lesion pixels
      kept inside the mask, on images with visible lesions).
- [ ] **5.20** Failure analysis: worst masks by IoU shown as a figure; causes
      named (dark lesions, shadows, leaf edges, stems).
- [x] **5.21** Similar-colour stress test: composite leaves onto backgrounds
      grouped by colour distance from the leaf (green foliage and grass to
      soil and neutral), and measure each model's accuracy per group. Shares
      code with tier A of DEC-015. Evidence: run S-BG1 in `EVIDENCE.md`;
      `results/v2/stress/`; rules in `docs/research/c2-design.md` section 5.
- [ ] **5.22** Speed of the mask and composite step per image (CPU), so the
      cost of background replacement is reported.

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

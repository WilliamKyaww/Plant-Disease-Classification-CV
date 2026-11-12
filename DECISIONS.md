# Decisions

Decisions that constrain future work. One stable identifier each. A changed
decision is marked superseded, not rewritten. "Accepted" means the owner agreed
it; "Proposed" means it is waiting for the owner.

---

## DEC-001: Research scope and aim

- **Status:** Accepted
- **Date:** 2026-11-11 (project brief signed by student and supervisor 2026-11-04)
- **Owners:** William Kyaw

### Context

The repository began as a PlantVillage-only benchmark. The submitted project
brief reframes it: high accuracy on controlled photographs does not show that a
model works on images from other sources.

### Decision

The dissertation evaluates how well CNNs and Vision Transformers generalise from
controlled leaf images to real-world images, investigates methods for reducing
the gap, and compares them with a pretrained vision-language model. The task is
image classification over the existing 15 crop and condition classes. Visual
explanations and an uncertainty analysis support the comparison in proportion;
they are not separate studies.

### Alternatives considered

- Object detection: PlantVillage has no boxes, so the source domain could not
  train a detector without synthetic composition, and detection metrics would not
  be comparable with the classification literature this project builds on.
- Severity grading, a demo application, mixture-of-experts models: out of scope.

### Consequences

- The older research questions in `context/project-context.md` (PlantVillage
  ranking, attention-map overlap as a main question, severity) are superseded.
- Detection annotations may still be used to crop leaves for evaluation.

### Revisit when

The supervisor asks for a change of scope.

---

## DEC-002: Historical evidence is preserved; new work uses protocol v2

- **Status:** Accepted
- **Date:** 2026-11-11

### Context

The 12-run benchmark of March 2026 used an image-level random split, saved no
per-image predictions, and none of its checkpoints survives (see `EVIDENCE.md`).

### Decision

Split v1 and every artefact under `results/phase2/` stay exactly as they are and
are reported as historical in-distribution evidence with their limitations. All
new experiments belong to protocol v2, with their own split, run records and
identifiers. The EfficientNet-B0 seed-44 product candidate stays outside
dissertation results.

### Alternatives considered

- Correcting v1 in place: destroys the record of what was actually run.
- Discarding v1: loses legitimate evidence and the history of the project.

### Consequences

- Every v2 comparison needs new runs.
- The v1 numbers must not be placed in the same table as v2 numbers without a
  clear label.

### Revisit when

Matching historical checkpoints are recovered (they could then be re-evaluated,
still labelled v1).

---

## DEC-003: PlantVillage split v2 groups photographs of the same leaf

- **Status:** Accepted and implemented
- **Date:** 2026-11-11

### Context

Measured with the dataset authors' leaf map and file-name leaf numbers, 2,444 of
the 3,096 v1 test images (79%) show a leaf that is also photographed in the v1
training set. The project brief requires images of one leaf to stay in one
split.

### Decision

Build split v2 from the v1 label universe with seed 42 and 70/15/15 targets,
stratified by class and capture series, such that no leaf is divided:

1. leaf identity from the upstream `leaf-map.json` (14,935 images), plus one
   verified series alias for Tomato Target Spot (1,404 images);
2. leaf numbers in file names for the greenhouse `Leaf N` series (1,579 images);
3. for the four series with no leaf identifier (2,715 images), contiguous
   train/validation/test segments in capture order separated by a 20-capture
   guard gap, because a leaf always occupies one contiguous run of captures
   (0 exceptions in 3,717 mapped leaves; longest run 17);
4. byte-identical and near-identical images always share a group.

Exclusions, fixed before any training: 160 guard-gap images, 14 redundant
byte-identical copies, and 2 healthy-leaf photographs filed under late blight.
Result: 14,250 / 3,101 / 3,111 images (20,462 in total).

### Alternatives considered

- Adopt the authors' published 80/20 split filtered to 15 classes: not inspected
  in detail; it has no validation partition and the treatment of unmapped images
  is unknown.
- Keep v1 and report the leakage: contradicts the brief.
- Send whole unmapped series to training: no images lost, but validation and
  test would then miss entire capture campaigns.

### Consequences

- 176 images (0.9%) are not used in v2; each is listed with its reason.
- For 2,555 of the 20,462 retained images (12%) the guarantee rests on the
  contiguity evidence, not on a recorded leaf identity. This is stated as a
  limitation.
- The v2 test partition contains 779 identified leaves plus 384 sequence images;
  uncertainty estimates should resample leaves, not images.

### Revisit when

A complete leaf map for the unmapped series becomes available, or an error in
the grouping is found (then build v3; never edit v2).

---

## DEC-004: Core architectures and pretrained weights

- **Status:** Accepted (architectures); exact weight identifiers Proposed
- **Date:** 2026-11-11

### Context

The historical benchmark used three CNNs and one transformer, and the
transformer alone started from ImageNet-21k weights. The brief asks for up to
two CNNs and up to two transformers.

### Decision

Core models: ResNet50 and ConvNeXt-Tiny (CNNs); ViT-Small/16 and Swin-Tiny
(transformers). All four start from ImageNet-1k-only weights with the exact
identifier recorded in every run. ResNet50 pairs with ViT-Small (about 22 to 26
million parameters) and ConvNeXt-Tiny with Swin-Tiny (about 28 million).
EfficientNet-B0 is kept as a baseline-only efficiency reference outside the core
comparison. ResNet18 results remain archived.

Proposed identifiers, to be confirmed when the registry is extended:
`resnet50.tv2_in1k`, `convnext_tiny.fb_in1k`, `deit_small_patch16_224.fb_in1k`,
`swin_tiny_patch4_window7_224.ms_in1k`, `efficientnet_b0.ra_in1k`.

### Alternatives considered

- The provisional four with EfficientNet-B0 as a core model: it is roughly five
  times smaller than Swin-Tiny, so family differences would be confounded with
  capacity.
- Only ResNet50 and ViT-Small: cheapest, but a single pair supports the weakest
  statement about the two families.

### Consequences

- Conclusions concern these four configurations, not CNNs or transformers in
  general. Training recipes behind the pretrained weights still differ.
- 12 training runs per experimental condition (plus 3 for the reference model
  where it is included).

### Revisit when

A model cannot be trained within the compute budget, or matched ImageNet-1k
weights turn out to be unavailable for one of them.

---

## DEC-005: Experimental scope

- **Status:** Accepted (amendment proposed in DEC-011)
- **Date:** 2026-11-11

### Decision

The "stronger core" study: leaf-grouped split; baseline; leaf-aware
augmentation (background replacement, leaf scale and position); a generic
augmentation control; a component ablation on ResNet50 and ViT-Small;
linear-probe diagnostic; a frozen CLIP-style zero-shot comparison; evaluation on
PlantDoc, Field-PV and potato field sets; calibration from saved outputs. The
feature-level methods of Gui et al. (auxiliary species head, channel orthogonal
constraint) were agreed as an ablation rather than a core condition.

### Alternatives considered

- Minimum viable study (baseline plus one intervention on two external sets).
- Adding field training data, LoRA, or an ImageNet-21k contrast: optional, at
  most one or two, only after the core is complete.

### Consequences

About 48 training runs, estimated at 40 to 45 T4-hours including overhead.

### Revisit when

See DEC-011.

---

## DEC-006: Datasets, roles and class scope

- **Status:** Accepted in principle; items marked unverified are Proposed
- **Date:** 2026-11-11

### Decision

- **Source:** PlantVillage (15 classes), split v2.
- **External test A:** PlantDoc classification release (12 of 15 classes).
- **External test B:** Field-PV from the FPDR repository (15 of 15 classes,
  227 images).
- **Potato field tests:** PLD and the Shabrina et al. dataset, subject to
  verifying access, licence and label meaning (unverified).
- **Optional field-training pool:** PlantWild v1, only for an added-field-data
  experiment, and only after de-duplication against the test sets.
- Training stays on 15 classes. Each external set is scored on the classes it
  supports, and the PlantVillage score is recomputed on the same subset.

Rejected: Syn-PV as field data, PlantSeg as an independent test, merged or
augmented PlantVillage repackagings, and apple, maize or grape datasets.

### Consequences

PlantDoc, Field-PV and PlantWild are all web-sourced, so duplicates across them
and against PlantVillage must be screened before use. Details and the class
mapping are in `Documentation/research/datasets.md`.

### Revisit when

A dataset fails verification, or a camera-captured tomato or pepper field set
with exact labels is found.

---

## DEC-007: Evaluation and model-selection rules

- **Status:** Accepted in outline; numeric details Proposed in `protocol.md`
- **Date:** 2026-11-11

### Decision

- External test sets are used once, for final evaluation only.
- Model selection uses PlantVillage validation data only. Because validation
  accuracy saturates near 100%, each run trains for a fixed number of epochs and
  the final checkpoint is evaluated.
- Primary metric macro-F1 over the supported classes; accuracy, per-class
  precision, recall, F1, support and confusion matrices alongside.
- Primary prediction space: the full 15-way output. Restricting predictions to
  the supported classes is a stated sensitivity analysis, applied to every model.
- Training seeds 41, 42 and 43. Mean and standard deviation over seeds, plus
  paired bootstrap intervals over test leaves or images for a small pre-declared
  set of comparisons.
- Every run saves per-image outputs, the checkpoint and its hash, the pretrained
  weight identifier, library versions, split hashes and the code commit.

### Consequences

The minimum class support, epoch count and learning-rate check must be fixed in
`protocol.md` before the first v2 baseline run.

---

## DEC-008: Compute and storage

- **Status:** Accepted (storage); GPU route Open
- **Date:** 2026-11-11

### Decision

External datasets and checkpoints are kept off the laptop (about 4 GB free) on
Google Drive or Kaggle; the repository holds manifests only. Training runs on a
hosted GPU.

### Open

Which GPU route (free Kaggle, Colab Pro, or a university GPU) and what budget.
Until decided, entry points target Colab with Drive persistence, as before.

---

## DEC-009: Documentation workflow

- **Status:** Accepted (instructed in the continuation brief)
- **Date:** 2026-11-11

### Decision

Adopt the Blank Repo conventions, adapted for research: `AGENTS.md` (with
`CLAUDE.md` as a pointer only), `STATE.md`, `BACKLOG.md`, `DECISIONS.md`,
`EVIDENCE.md` in place of `FEATURES.md`, and `Documentation/research`,
`planning`, `journal` and `reviews`. The journal doubles as the project diary
the module asks for and as the record of AI assistance.

### Alternatives considered

- Keeping only `context/project-context.md`: a single long handover that mixes
  history, plans and results, and went stale between refreshes.

### Consequences

Older plans and phase records become history. Moving them under
`Documentation/history/` is proposed and waits for the owner's approval.

---

## DEC-010: Literature and citation policy

- **Status:** Accepted
- **Date:** 2026-11-11

### Decision

Prefer recent, peer-reviewed sources; the supervisor favours newer work. Older
papers are cited where they are the origin of a method or dataset. Preprints are
marked as such. Each paper note records how far the source was read. Publisher
PDFs are kept locally in a Git-ignored folder; notes and BibTeX are tracked.
`references.bib` contains only entries whose details were checked against the
source.

---

## DEC-011: Experimental conditions as a ladder (amends DEC-005)

- **Status:** Proposed
- **Date:** 2026-11-11

### Context

Two things became available after DEC-005 was agreed. The submitted brief lists
all four methods of Gui et al. in objective 4. The full paper reports that each
component alone improves its field test (Table 4), including the two
feature-level methods, and its baseline already includes colour and geometric
augmentation.

### Proposal

Run four conditions on all four core models, three seeds each (48 runs):

| Condition | Training recipe | What the step isolates |
| --- | --- | --- |
| C0 | Plain fine-tuning, minimal augmentation | The raw gap |
| C1 | C0 + basic colour and geometric augmentation (the paper's baseline; this is the generic-augmentation control) | Ordinary augmentation |
| C2 | C1 + background replacement + leaf resizing | Leaf-aware augmentation |
| C3 | C2 + auxiliary species head + channel orthogonal constraint | Feature-level methods on top of augmentation |

Component ablation on ResNet50 and ViT-Small: background replacement only and
leaf resizing only, on top of C1 (12 runs). Species head only and orthogonal
constraint only are optional (12 runs).

### Alternatives considered

- DEC-005 as agreed: cheaper by 12 runs, but objective 4 is then only partly
  met and the paper's own baseline is not reproduced.

### Consequences

60 core runs instead of 48 (roughly 9 more T4-hours). The paper reports no
combination of the two augmentations without the feature-level methods, so C2
adds something the paper does not show.

---

## DEC-012: Uncertainty analysis method

- **Status:** Proposed
- **Date:** 2026-11-11

### Context

Objective 5 includes an uncertainty analysis, and earlier notes name Monte Carlo
dropout. The existing helper is not valid for any benchmark model: none has
dropout above zero, and it switches BatchNorm to batch statistics.

### Proposal

Use the three seeds of each model as a deep ensemble, alongside single-model
softmax confidence, and report calibration (expected calibration error,
negative log-likelihood, Brier score) and selective prediction (error against
coverage) on PlantVillage and on the external sets. Temperature scaling is
fitted on PlantVillage validation only. Monte Carlo dropout is included only if
the models are trained with a dropout layer before the classifier, and is then
run with BatchNorm frozen.

### Alternatives considered

- Monte Carlo dropout as the main method: needs trained dropout in every model
  and adds a design choice that differs between CNNs and transformers.

### Consequences

No extra training runs. Deprecate `mc_dropout_predict` in `src/training.py`.

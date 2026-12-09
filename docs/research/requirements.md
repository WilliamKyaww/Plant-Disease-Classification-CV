# Research Requirements

## Document status

- **Status:** Aim and objectives accepted (project brief signed by student and
  supervisor on 2026-11-04). Research questions and hypotheses agreed in outline
  on 2026-11-11; wording may be refined with the supervisor.
- **Last updated:** 2026-11-12
- **Replaces:** the research questions in the October 2026 handover
  (`docs/history/project-context.md`)

This document says what the dissertation must establish. How it will be
established is in `protocol.md`; what has been established is in `EVIDENCE.md`.

## Working title

Evaluating Cross-Dataset Generalisation of CNNs and Vision Transformers for Crop
Leaf Disease Classification

## Problem

Plant disease classifiers reach very high accuracy on PlantVillage, whose
photographs show single leaves on plain backgrounds under controlled conditions.
Accuracy falls sharply on images from other sources. Mohanty et al. (2016)
reported 99.35% on held-out PlantVillage images and about 31% on two small sets
of web images; Gui et al. (2021) reported 99.72% falling to 41.81% on their
field test set. A PlantVillage score therefore says little about use in the
field, and it is unclear which model families and which training methods reduce
the drop.

## Aim

To evaluate how well CNNs and Vision Transformers generalise from controlled
leaf images to real-world images, investigate methods for reducing this
generalisation gap, and compare their performance with a pretrained
vision-language model.

## Objectives

As submitted in the project brief:

1. Review relevant research on plant disease classification, cross-dataset
   generalisation and vision-language models, and identify suitable datasets and
   reusable code.
2. Prepare compatible class labels and reproducible data splits, along with
   image-integrity checks and screening for duplicates and data leakage.
3. Implement and benchmark up to two CNNs and up to two Vision Transformers
   using the same data partitions and repeated training runs.
4. Implement a research paper's methodologies (background replacement, leaf
   resizing, auxiliary species classification, channel orthogonal constraint),
   adapt them to the selected transformers where appropriate, and test which
   changes improve field performance.
5. Compare accuracy, macro F1, recurring errors and variation across runs,
   supported by visual explanations and an uncertainty analysis.

## Research questions

| ID | Question | Objectives |
| --- | --- | --- |
| RQ1 | How far does each model's performance fall between held-out PlantVillage images and images from other sources, measured on the same classes? | 2, 3, 5 |
| RQ2 | With pretraining data and tuning effort matched, do the two transformers lose less than the two CNNs? | 3, 5 |
| RQ3 | Which training changes narrow the gap: ordinary augmentation, leaf-aware augmentation (background replacement, leaf resizing), or the feature-level methods of Gui et al.? Does the answer differ between CNNs and transformers? | 4, 5 |
| RQ4 | How does a frozen vision-language model with no plant-specific training compare with the fine-tuned models on the same images? | 1, 5 |

Supporting analyses, not separate questions: where the errors fall (per class
and per crop), whether confidence and ensemble disagreement flag errors on field
images, and whether attribution maps move from background to leaf under the
augmentations.

## Hypotheses

Directional, and written before any protocol-v2 run. A negative or null result
is a legitimate finding and will be reported as such.

- **H1.** Every model scores lower on each external set than on the PlantVillage
  test partition, on matched classes.
- **H2.** The transformers lose less than the CNNs. (Bai et al., 2021, report an
  out-of-distribution advantage for transformers under matched training; whether
  it holds for this task is the question.)
- **H3.** External macro-F1 rises from plain fine-tuning to ordinary
  augmentation to leaf-aware augmentation. (Gui et al., 2021, report gains from
  each component on a ResNet50; transformers are untested.)
- **H4.** No direction is assumed for the vision-language comparison. Published
  zero-shot accuracy on PlantDoc lies between about 26% and 36% over 27 classes,
  depending on the checkpoint (Stevens et al., 2024; Wei et al., 2024). That is
  inside the range reported for PlantVillage-trained models, so either outcome
  is plausible.

No accuracy target is set. The earlier expectation of "about 32%" on field
images came from Mohanty et al.'s web-image result on 38 classes and does not
apply to this class subset or these test sets.

## Scope

### In scope

- Image classification over 15 classes: bell pepper (2), potato (3), tomato (10).
- Training on PlantVillage only for the core study (source-only generalisation).
- Four core architectures and one small reference model.
- Evaluation on independently sourced image sets with documented class mapping.
- A bounded, frozen, zero-shot vision-language comparison.
- Calibration, uncertainty and attribution analyses that reuse saved outputs.

### Out of scope

- Object detection, lesion segmentation and severity grading.
- New architectures, mixture-of-experts models, generated explanations.
- Product work: serving, mobile integration, the seed-44 release candidate.
- Fine-tuning a vision-language model.
- Field trials, surveys or user testing (the ethics form covers secondary data
  only).

### Optional, only after the core is complete

Adding field images to training with a matched-size control; LoRA on the
transformers; an ImageNet-21k versus ImageNet-1k contrast for ViT-Small.

## Constraints

| Constraint | Detail |
| --- | --- |
| Module | COC257 (Part C, 40 credits): requires computer science and AI content; no novelty requirement |
| Deadlines | January deliverable 11:00, 13 January 2027; final report 11:00, 28 April 2027 |
| Compute | No local GPU. Hosted GPU only; route and budget open (DEC-008) |
| Storage | About 4 GB free locally; datasets and checkpoints stay on Drive or Kaggle |
| Licences | PlantVillage CC BY-SA 3.0 (upstream dataset card); PlantDoc CC BY 4.0; PlantWild CC BY-NC-ND 4.0; Field-PV has no stated licence |
| Generative AI | Use must be acknowledged under the university policy; the journal records it |
| Literature | Recent, peer-reviewed sources preferred (supervisor) |

## Deliverables

1. The dissertation report.
2. This repository: code, tests, manifests, run records and documentation.
3. January deliverable: draft table of contents, a technical chapter and a
   revised workplan.
4. A demonstration or presentation after submission.

## Completion criteria

The study is complete when, whatever the direction of the results:

- every reported number traces to a saved run record, checkpoint hash and
  per-image output file;
- each gap is reported on a matched class set with a stated prediction space and
  an interval;
- every core condition has three seeds on all four core models;
- exclusions, class mappings and prompts were fixed before the results they
  affect were seen;
- limitations and threats to validity are stated alongside the findings.

## Mapping to the marking guidelines

| Criterion | Evidence in this project |
| --- | --- |
| Knowledge and understanding (30%) | Literature notes and review; explanation of the methods and of why PlantVillage scores mislead |
| Cognitive abilities (30%) | Requirements, protocol, decision record, treatment of leakage and validity |
| Practical abilities (30%) | The pipeline, tests, experiments, statistical evaluation |
| Transferable skills (10%) | Roadmap against deadlines, diary, structured report |

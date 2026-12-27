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

- The older research questions in the October 2026 handover
  (`docs/history/project-context.md`: PlantVillage ranking, attention-map overlap
  as a main question, severity) are superseded.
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

### Amendment 2026-12-10 (owner): EfficientNet-B0 dropped

EfficientNet-B0 is no longer part of the study and is not reported in the
dissertation, its figures or supervisor material. Its learning-rate check runs
and three C0 runs (LR-1, C0-1) stay in `results/v2/` unchanged, because saved
evidence is never deleted; they are excluded from every table. No further
EfficientNet-B0 runs are made. Reason: the owner presents the study as four
models, two per family, and the reference model added confusion without
answering a research question.

---

## DEC-005: Experimental scope

- **Status:** Accepted; amended by DEC-011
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
mapping are in `docs/research/datasets.md`.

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

- **Status:** Accepted
- **Date:** 2026-11-11 (storage); 2026-11-12 (compute)

### Context

The laptop has no GPU and about 4 GB of free disk. The owner will not pay for
compute and does not want to use university machines. In March 2026 the 12-run
benchmark (6 GPU-hours) exhausted one free Colab account. Colab publishes no
limits for its free tier, offers unattended execution only on paid plans, and
lists using several accounts to get round limits as disallowed.

### Decision

- Free tiers only.
- Kaggle is the primary platform for training runs; Colab is the secondary
  route and is used for short interactive work.
- External datasets and checkpoints are kept on Kaggle or Google Drive; the
  repository holds manifests only.
- Code in `src/` is platform-neutral, and every run can resume after an
  interruption.

### Alternatives considered

- Colab only: familiar, but sessions need an open browser and can end without
  warning, and the quota is unknown in advance.
- Colab Pro or a university GPU: ruled out by the owner.

### Consequences

- Kaggle's weekly GPU quota is reported by third parties as about 30 hours; the
  official page could not be read on 2026-11-12, so the figure is unverified
  until the owner reads it from the account. GPU and internet access there need
  a phone-verified account.
- The study needs roughly 40 to 55 T4-hours for 60 runs including tuning, smoke
  runs and failures (an estimate; see DEC-011), spread over December to
  February.
- Using a second account to extend a quota is not an option.
- **Amendment 2026-12-09 (owner):** no Colab entry notebook is built (task 2.14
  withdrawn); Kaggle alone covers the estimate. Revisit if Kaggle becomes
  unusable. The Kaggle kernel pins its environment to the image of its first
  version (PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.30, CUDA 13.0), so all
  protocol-v2 runs share one library set; each run still records its versions.
  Runs use both T4 GPUs of a Kaggle session, one run per GPU.

### Revisit when

The measured cost of the first baseline runs differs materially from the
estimate, or a platform changes its free tier.

---

## DEC-009: Documentation workflow

- **Status:** Accepted (instructed in the continuation brief)
- **Date:** 2026-11-11

### Decision

Adopt the Blank Repo conventions, adapted for research: `AGENTS.md` (with
`CLAUDE.md` as a pointer only), `STATE.md`, `BACKLOG.md`, `DECISIONS.md`,
`EVIDENCE.md` in place of `FEATURES.md`, and documentation folders for research,
planning, journal and reviews. The journal doubles as the project diary the
module asks for and as the record of AI assistance.

### Alternatives considered

- Keeping only the single handover document (now
  `docs/history/project-context.md`): it mixes history, plans and results, and
  went stale between refreshes.

### Consequences

Older plans and phase records become history. The folder layout was settled in
DEC-013.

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

- **Status:** Accepted
- **Date:** proposed 2026-11-11; accepted 2026-11-12

### Context

Two things became available after DEC-005 was agreed. The submitted brief lists
all four methods of Gui et al. in objective 4. The full paper reports that each
component alone improves its field test (Table 4), including the two
feature-level methods, and its baseline already includes colour and geometric
augmentation.

### Decision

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

The rungs are run in order, so each completed rung can be reported on its own:
C0 in December; C1 and C2 next; then the ablation and C3.

### Alternatives considered

- DEC-005 as agreed: cheaper by 12 runs, but objective 4 is then only partly
  met and the paper's own baseline is not reproduced.
- One CNN and one transformer, two conditions (baseline and full method), 12
  runs: raised by the owner as a fallback. Rejected as the plan because one
  model per family cannot separate a family effect from a model effect (RQ2),
  and two conditions show whether the full recipe helps but not which change
  helps (objective 4). The compute saved is not needed.

### Consequences

60 core runs instead of 48. Estimated at 30 to 40 T4-hours for the runs
themselves at 20 epochs, and 40 to 55 with the learning-rate check, smoke runs
and failures. The estimate is extrapolated from the March 2026 runs (60 to 83
seconds per epoch) and is unmeasured for the new models and augmentations. The
paper reports no
combination of the two augmentations without the feature-level methods, so C2
adds something the paper does not show.

### If compute or time runs short

Reduce in this order and record the change here: drop the optional ablation;
run C3 on ResNet50 and ViT-Small only; drop the component ablation. The four
models at C0 to C2 are kept.

### Revisit when

Measured run times from phase 03 put the total above what the free quota allows
before the end of February 2027.
### Amendment (2026-12-15, owner): component ablation on all four models
The component ablation (A-BR, A-LR) is extended to ConvNeXt-Tiny and Swin-Tiny
(12 more runs, training kernel version 8, same code commit `96ce187` and recipe
as run AB-1), with the same robustness test of the new models. Reason: compute
is ample (an 8-hour session; Kaggle's weekly quota resets on Friday nights), and
four models let the ablation say whether the pattern holds for both models of
each family rather than one. The extension was decided after the two-model
results were seen; it adds models, not choices, and all 24 runs are reported
whatever they show, with the analysis used for AB-1.
### Amendment (DEC-016, owner): the optional feature-level ablation
Species head only and orthogonal constraint only (task 5.14) are run on C2 on
all four models (24 runs), whatever C3 shows, as quota allows. The rule was
fixed before any C3 result. They are still the first item dropped if compute
runs short.

---

## DEC-012: Uncertainty analysis method

- **Status:** Accepted
- **Date:** proposed 2026-11-11; accepted 2026-11-12

### Context

Objective 5 includes an uncertainty analysis, and earlier notes name Monte Carlo
dropout. The existing helper is not valid for any benchmark model: none has
dropout above zero, and it switches BatchNorm to batch statistics. The technique
itself is sound when a model is trained with dropout and only the dropout layers
are left active at test time.

### Decision

Use the three seeds of each model as a deep ensemble, alongside single-model
softmax confidence, and report calibration (expected calibration error,
negative log-likelihood, Brier score) and selective prediction (error against
coverage) on PlantVillage and on the external sets. Temperature scaling is
fitted on PlantVillage validation only.

Monte Carlo dropout is not part of the core. It remains an optional comparison
(task 7.06): a dropout layer trained before the classifier in every model, with
BatchNorm frozen at test time.

### Alternatives considered

- Monte Carlo dropout as the main method: needs trained dropout in every model;
  inside the backbone it would mean different changes for CNNs and
  transformers, and before the classifier only it captures little.
- Test-time augmentation, feature-distance scores, evidential or Laplace
  methods: each adds a method to explain and tune for a supporting analysis.

### Consequences

No extra training runs. Deprecate `mc_dropout_predict` in `src/training.py`
(task 2.16).

---

## DEC-013: Documentation layout and phase checklists

- **Status:** Accepted and implemented
- **Date:** 2026-11-12

### Context

The owner asked for the documentation folder to be renamed `docs`, for the old
plans and phase records to move out of the way together with less relevant
folders such as `FYP` and `Curriculum Vitae`, and for numbered phase checklists
with `[ ]`, `[~]` and `[x]` marks, modelled on three of his other projects.

### Decision

- `Documentation/` is now `docs/`.
- `docs/history/` holds the superseded material with its internal layout kept:
  `plans/`, `phase1/` to `phase3/`, `archive/`, `notes/` (formerly
  `Documentation/docs/`), `reviews/` (the March 2026 review of the v1 phase 1
  gate) and `project-context.md` (formerly `context/`).
- `docs/reference/` holds local-only material and is ignored by Git: `FYP/` and
  `Curriculum Vitae/`.
- `docs/checklists/phase-NN-name.md` holds the granular tasks of each phase and
  is the task source of truth; `BACKLOG.md` keeps only work outside the phases.
- Commit messages carry no `Co-Authored-By` trailer.

### Alternatives considered

- Dated checklist names as in the Blank Repo template: the owner asked for
  numbered phases, as in his Clockwork and Manuscript projects.
- Rewriting the old paths inside the historical documents: they describe the
  repository as it was, so they are left alone.

### Consequences

- Links between the historical documents still resolve because their relative
  layout is unchanged; references in them to `Documentation/` or
  `Markdown Files/` are stale by design.
- The journal entry for 2026-11-11 uses the old `Documentation/` paths.

---

## DEC-014: Photographs labelled differently in two external test sets

- **Status:** Accepted and implemented (`src/data_v2.py::excluded_from_scoring`)
- **Date:** proposed 2026-11-12; accepted by the owner 2026-12-09, before any model
  was scored on an external set
- **Detail:** `docs/research/external-test-sets.md` lists all 23 shared photographs

### Context

23 photographs appear in both PlantDoc and Field-PV (checked by eye; both sets
were collected from web image searches). In 6 the two datasets give different
labels:

| PlantDoc label | Field-PV label | Note |
| --- | --- | --- |
| Tomato Septoria leaf spot | Tomato Target Spot | The photograph carries the printed caption "Septoria Leaf Spot" |
| Tomato bacterial spot | Pepper bacterial spot | |
| Tomato bacterial spot | Tomato Septoria leaf spot | Two different photographs |
| Tomato bacterial spot | Tomato Target Spot | |
| Potato early blight | Potato late blight | PlantDoc's file name contains "Phytophthora-Infestans", the late-blight pathogen |

At least one label in each pair is wrong. The frozen manifests keep all 12
images (protocol section 3 records overlap without removing it). This was found
before any model was evaluated, so a rule chosen now cannot be tuned to results.

### Proposal

Treat a photograph whose copies in two external test sets carry different labels
like a within-set duplicate with conflicting labels: leave it out of scoring in
both sets. The 17 overlaps with agreeing labels stay in both sets; results are
also reported with them removed, as a check on how far the two test sets are
independent.

Effect: Field-PV loses 6 of 227 images (Target Spot falls from 11 to 9; Septoria
from 17 to 15; pepper bacterial spot from 13 to 12; potato late blight from 15
to 14). PlantDoc loses 6 of 1,021 scored images.

### Alternatives considered

- Keep every image as labelled: simplest, but at least six scored labels are
  known to be contradictory.
- Correct the labels by judgement: neither of us is a plant pathologist, and
  relabelling test data invites bias.

### Consequences

The rule is applied at evaluation time from the `also_in` column of the PlantDoc
manifest; the frozen manifests do not change.

---

## DEC-015: Real-world testing in winter

- **Status:** Accepted in part (owner, 2026-12-10): tiers A and B accepted;
  tiers C and D deferred until the owner has spoken to Derby College. Tasks
  6.15 to 6.23.
- **Date:** 2026-12-10

### Context

At the 10 December meeting the supervisor gave a mark guide: classification
alone caps at about 65%, well-evaluated background removal 65 to 70%, and a
camera or field experiment above 70%. She suggested field testing with growers
(Sunday markets, Derby College) or a digital simulation. Leaf diseases of the
three crops appear outdoors from about July, after the 28 April deadline;
markets sell produce, not leaves.

### Proposal

Tiers, cheapest first (detail in the owner's note `Real-World Testing
Options.md`, Dissertation folder):

- **A.** Simulated real-world corruptions of the existing test sets (lighting,
  blur, noise, compression, resolution, real and similar-colour backgrounds,
  framing), as robustness curves per model.
- **B.** Phone-camera recapture of diseased test images, and printed leaves
  photographed on real backgrounds.
- **C.** Camera-captured healthy leaves of real potato, tomato and pepper plants
  (grown or found under glass): false-alarm rate and crop recognition.
- **D.** The best model on a phone through the Verdanta app: on-device latency,
  consistency across repeated photos, model size.

No plant is ever infected on purpose.

### Consequences if accepted

New regime "camera-captured" kept separate from the web test sets; tiers B and
C are new test sets with their own frozen manifests, used for evaluation only.
Tier D brings app work into scope (currently in the icebox), limited to
measurements. Ethics: permission for others' plants; no people in photographs;
check the Ethical Awareness Form.

---

## DEC-016: C3 method definitions (species head and channel orthogonal constraint)

- **Status:** Accepted (owner). His decisions are dated 15 December 2026 in his
  message and were recorded on 27 December 2026. Both dates are before any C3
  code, run or result.
- **Detail:** `docs/research/c3-design.md` (version 2); review and resolution
  in `docs/reviews/2026-12-12-c3-design-astra.md`; protocol section 8.

### Context

Gui et al. (2021) define the species classification task and the channel
orthogonal constraint for ResNet50 only. Their released code differs from
their text in the constraint (it compares spatial positions, not channels).
The draft design (12 December) was reviewed by Astra 6.3, who found nine
must-fix items. The author's resolution left four decisions to the owner. The
owner accepted every recommendation.

### Decision

1. **Channels, not positions.** The orthogonal constraint compares the
   channel maps of the last feature map, as in the paper's text (Eq. 1,
   Fig. 6). The released code's position-wise matrix is recorded as a
   difference in the source, not adopted.
2. **Reduction: mean squared cosine.** For each image, channels whose
   Euclidean norm is 1e-6 or less are left out. The rest are scaled to unit
   length, and the loss is the mean squared cosine over all pairs of distinct
   valid channels. An image with fewer than two valid channels contributes
   zero, and the batch loss is the mean over images. The weight α = 0.1 comes
   from the paper and is not tuned. This is an adaptation of the paper's
   largest off-diagonal value. The reasons: the largest value passes a
   gradient to one pair of channels per image (out of about 2.1 million for
   ResNet50), and none when that pair is an exact duplicate; and the paper's
   released code computes neither form. The paper's largest |cosine| is
   computed every training batch without gradient and logged per epoch. It is
   never trained on.
3. **Species loss weighted by inverse crop frequency**, N / (3 × n_crop) from
   the training split only: pepper 2.773, potato 3.175, tomato 0.430
   (14,250 images; tomato 77.5%). This is an adaptation; the paper's species
   loss is unweighted.
4. **Layers.** The species head reads the output of the stage ending at
   stride 16. The constraint reads the output of the last stage. Both are raw
   outputs without intermediate normalisation, and ViT-Small's are patch
   tokens only, without the class token. The layers: ResNet50 `layer3` and
   `layer4`; ConvNeXt-Tiny `stages.2` and `stages.3`; Swin-Tiny `layers.2` and
   `layers.3`; ViT-Small block 10 of 12 (`blocks.9`) and `blocks.11`. The
   choice for ViT-Small is by depth alone: the other three models end their
   third stage at 81 to 83% of their depth, and block 10 of 12 is at 83%.
5. **Task 5.14 fixed now.** Species head only and constraint only, each added
   to C2, on all four models with seeds 41 to 43 (24 runs). They are run
   whatever C3 shows, as quota allows. This amends DEC-011, where the single
   parts were optional, on ResNet50 and ViT-Small only, and to be decided
   after C3.
6. **The species head is never run on PlantDoc or Field-PV.** Its crop
   accuracy is reported on PlantVillage validation. Crop accuracy on the
   external sets stays the one derived from the disease head
   (`src/coarse_tasks.py`).
7. **Astra's other findings are implementation requirements.** These are:
   checkpoints the existing loaders read; the full C3 specification in the run
   record, checked on resume; extra outputs in training only; C3 registered in
   the runner, the transforms and the Kaggle entry; a missing background
   manifest is an error; the hand-computed loss tests; and checks on output
   hashes and seed completeness before scoring. The list is in
   `c3-design.md` section 5.

Everything else is as in C2: the disease loss, optimiser, learning rates,
schedule, 20 epochs, batch 32, seeds and augmentation. There is no label
smoothing, no backbone freezing and no added dropout.

### Alternatives considered

- **The paper's largest value.** It is the published definition, so it is the
  more faithful replication. It was rejected because of its weak and stalling
  gradient (answer 5 of the review), and because the released code did not
  compute it either.
- **Positions (the released code).** This does not match the method's name or
  its text.
- **An unweighted species loss.** This is closer to the paper. It was
  rejected for consistency with the class-weighted disease loss, given that
  77.5% of training images are tomato.
- **ViT-Small block 9 (75% of depth), or including the class token.** Block 10
  matches the other models' depth more closely, and the class token has no
  image position.
- **Deciding 5.14 after C3, or running it on two models only.** A decision
  taken after the result would risk being driven by it. Four models match the
  extended C2 ablation (DEC-011 amendment, 15 December).
- **A species-head reading on the external sets.** This contradicts the rule
  that evaluation uses the disease head only, and would add a test-set result
  that could steer interpretation.

### Consequences

- C3 is Gui et al.'s two feature-level methods as adapted here, not an exact
  reproduction. `c3-design.md` section 6 lists every difference.
- C3 minus C2 identifies the joint effect of the two additions. Task 5.14
  separates each part on C2. Interactions are not identified.
- Cost: C3 is 12 runs (about 10 hours of session time). Task 5.14 is 24 runs
  (about 20 hours, two sessions).
- If compute runs short, DEC-011's order still applies: task 5.14 is dropped
  first.

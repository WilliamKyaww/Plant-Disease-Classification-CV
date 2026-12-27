# Experimental Protocol (v2)

## Document status

- **Last updated:** 2026-12-27 (section 8: C3 definitions, DEC-016)
- **Supersedes:** protocol v1 (the March 2026 benchmark), which stays on record
  in `EVIDENCE.md` and is not modified.

Each section carries one of these labels:

| Label | Meaning |
| --- | --- |
| **Implemented** | Exists in the repository and is tested |
| **Accepted** | Agreed by the owner; not yet implemented |
| **Proposed** | A recommendation waiting for the owner; may change |

Nothing in this document is a result. Results appear only in `EVIDENCE.md`.

## 1. Regimes (Accepted)

Every experiment declares one regime, and results from different regimes are
never pooled.

| Regime | Information the model may use | Role in this study |
| --- | --- | --- |
| In-distribution | PlantVillage train and validation | Reference point (PlantVillage test) |
| Source-only cross-dataset | PlantVillage train and validation, plus declared external pretraining | **Core study** |
| Added field training data | An independent, de-duplicated field pool for training and validation | Optional extension |
| Zero-shot vision-language | A pretrained image-text model and prompts fixed in advance; no fitting | Bounded comparison |
| Domain adaptation, test-time adaptation | Target-domain images | Not used |

External test images and labels never influence fitting, checkpoint choice,
hyperparameters, prompts or exclusion rules.

## 2. Source data: PlantVillage split v2 (Implemented)

Files: `manifests/plantvillage/splits/v2/`. Builder: `src/build_split_v2.py`.
Grouping rules: `src/leaf_groups.py`. Decision: DEC-003.

### Why v1 was replaced

Split v1 assigned images independently. PlantVillage holds several photographs
of each leaf (typically four), so v1 put photographs of the same leaf in
training and test: 2,444 of 3,096 test images (79%) show a leaf that is also in
v1 training. Mohanty et al. (2016) and Gui et al. (2021) both kept same-leaf
images on one side of their splits.

### How leaves are identified

| Evidence | Images | Rule |
| --- | --- | --- |
| Upstream leaf map | 14,935 | Class and leaf number from the authors' `leaf-map.json` |
| Upstream leaf map through an alias | 1,404 | Tomato Target Spot: local series `Com.G_TgS_FL` is `com.g_fl` in the map (all 1,404 numbers match) |
| Leaf number in the file name | 1,579 | Greenhouse series named `<series> Leaf <n>`; `.k` and `Day d` suffixes are further photographs of leaf `n` |
| Capture sequence | 2,715 | Four series with no leaf identifier: cut into contiguous train, validation and test segments in capture order, separated by a 20-capture gap |
| Neighbour of a mapped leaf | 1 | One unmapped image inside a mapped series: joined to both neighbouring leaves |
| Singleton | 4 | Web-style file names with no capture information |

Byte-identical images and images within 2 bits of 64-bit dHash are always in one
group.

The capture-sequence rule rests on a measurement: in all 16 mapped series, every
one of 3,717 leaves occupies a single contiguous run of captures. Runs are 4
captures long in 13 series and at most 17 in the three `JR_` series. A 20-capture
gap cannot be bridged by a run of that length.

### Exclusions (fixed before any model is trained)

| Rule | Images |
| --- | --- |
| Guard gap between segments of a capture-sequence series | 160 |
| Redundant byte-identical copy (one copy kept) | 14 |
| Leaf filed under two classes: copies outside the series' home folder | 2 |

The two label conflicts are photographs named `GH_HL Leaf 170` and
`GH_HL Leaf 173.2` (greenhouse healthy series) in the Tomato Late Blight folder;
other photographs of the same leaves are in Tomato Healthy.

### Result

| Partition | Images | Share |
| --- | --- | --- |
| Train | 14,250 | 69.6% |
| Validation | 3,101 | 15.2% |
| Test | 3,111 | 15.2% |
| Excluded | 176 | |

Assignment is seeded (42), stratified by class and capture series, and takes
leaf groups in random order so that group sizes and capture campaigns are
balanced across partitions. Per-class counts are in `report.json`.

### Guarantees and their limits

- No leaf group, duplicate or near-duplicate crosses a partition (tested).
- For the 2,555 retained capture-sequence images (12%), separation relies on the
  contiguity evidence above, not on a recorded leaf identity.
- The test partition holds 779 identified leaves and 384 sequence images. Images
  of one leaf are not independent; intervals resample leaves (section 9).
- Split v2 does not remove PlantVillage's deeper bias: each class comes from one
  to three capture campaigns, so background and lighting correlate with the
  label (Noyan, 2022). That bias is part of what the study measures.

## 3. External data (Implemented)

Roles and class coverage are in `datasets.md`. In brief: PlantDoc (test A) and
Field-PV (test B) are the two external tests for all models; two potato field
sets are added if they pass verification; PlantWild is used only if the optional
added-field-data experiment runs.

Before any external set is used, a frozen manifest
(`manifests/external/<dataset>/<version>/`, built by `src/external_manifest.py`)
lists every image of the evaluated classes with SHA-256, dHash, size, source
folder and mapped class, and records each exclusion with its rule. The class
map is `manifests/external/class_map.csv`. Releases held in a Git repository are
read from a pinned commit, and every file is checked against that commit's
content hash.

Exclusion rules, applied mechanically in this order of priority, and fixed
before any model is evaluated:

1. **Unreadable:** the file does not decode as an image.
2. **Matches PlantVillage:** byte-identical to, or within 2 bits of 64-bit dHash
   of, any PlantVillage image (the training source).
3. **Duplicate with conflicting labels:** byte-identical or near-identical
   (dHash within 2 bits) copies carry different labels; every copy is removed.
   Byte identity is checked against every class of the release, including
   classes not evaluated; near identity only among the evaluated classes.
4. **Further copy:** of a group of same-label duplicates, the first by path is
   kept and the others removed.

Overlap between two external test sets is recorded (`also_in`) and does not
remove an image, because neither set is used for training. Whether photographs
labelled differently in two test sets are left out of scoring in both (DEC-014,
accepted 2026-12-09); every external result is also reported with all 23
shared photographs removed, as a check on how independent the two sets are
(`docs/research/external-test-sets.md`). Classes below
the minimum support are not removed from the manifest; the support rule is
applied at evaluation (section 4). No image is removed for being difficult.

## 4. Classes and matched-label evaluation (Accepted)

- All models are trained on the 15 PlantVillage classes.
- An external set supports a class if it has an exact or conditional mapping
  (`datasets.md`) and at least the minimum number of images.
  Minimum: **5 images** (accepted by the owner 2026-12-09, before any model was
  scored on an external set). PlantDoc is then scored on 12 classes (its
  Tomato Spider Mites class has 2 images) and Field-PV on all 15.
- For each external set S with supported classes K(S):
  - **primary score:** images of K(S) only, predictions over all 15 outputs, a
    prediction outside K(S) counts as an error, macro-F1 averaged over K(S);
  - **sensitivity score:** the same images with predictions restricted to K(S);
  - **matched source score:** the PlantVillage test partition restricted to
    K(S), scored the same way.
- The gap for S is the matched source score minus the score on S. A gap is never
  computed between different class sets.
- Per-class precision, recall, F1 and support are always reported; a class with
  no predicted or no true images scores 0 for the undefined quantity and is
  flagged.

## 5. Models and pretrained weights (Accepted; identifiers Proposed)

| Role | Model | Proposed weights | Parameters (ImageNet head) |
| --- | --- | --- | --- |
| Core CNN | ResNet50 | `resnet50.tv2_in1k` | 25.6 M |
| Core CNN | ConvNeXt-Tiny | `convnext_tiny.fb_in1k` | 28.6 M |
| Core transformer | ViT-Small/16 | `deit_small_patch16_224.fb_in1k` | 22.1 M |
| Core transformer | Swin-Tiny | `swin_tiny_patch4_window7_224.ms_in1k` | 28.3 M |
| Reference (baseline only) | EfficientNet-B0 | `efficientnet_b0.ra_in1k` | 5.3 M |

All are ImageNet-1k only. Parameter counts were measured with timm 1.0.25. The
pairings follow comparisons recalled from the literature and still to be
confirmed against the full texts when their notes are written: ResNet-50 with
DeiT-Small (Bai et al., 2021) and ConvNeXt-Tiny with Swin-Tiny (the ConvNeXt
paper). The historical ViT-Small used ImageNet-21k weights and is not comparable
with these.

**Pretrained, not from scratch.** No architecture is written or trained from
scratch. Each model is built by `timm` from the pinned ImageNet-1k weights
above. Its 1,000-class head is replaced by a randomly initialised 15-class
linear head, and all weights are then fine-tuned on PlantVillage (full
fine-tuning). Training from random weights is ruled out for three reasons:
14,250 training images are too few for models of 22 to 29 million parameters;
the primary paper also fine-tunes an ImageNet-pretrained ResNet50; and the
study concerns how fine-tuned pretrained models, as used in practice,
generalise. Written for this project: the split, data loading, training
runner, evaluation and statistics (`src/`). The C2 augmentations and the C3
species head and orthogonal loss (section 8) are also implemented here, adapted
from Gui et al. (2021).

Stated limit: the pretrained weights come from different training recipes, and
four models cannot rank architecture families in general.

## 6. Training recipe (Accepted 2026-12-09)

Fixed before the first baseline run: the table below, weight decay 1e-4 (as v1)
and the learning rates chosen by the check, in the table after it.

| Item | Proposal | Reason |
| --- | --- | --- |
| Input | 224×224, ImageNet mean and standard deviation, bicubic resize | All five weight sets expect it |
| Optimiser | AdamW | As v1 |
| Learning rate | One value per model from {3e-5, 1e-4, 3e-4}, chosen on PlantVillage validation loss with seed 41 and the C0 recipe, then fixed for every condition | Equal tuning opportunity; validation accuracy is saturated, loss is not |
| Schedule | 1 warm-up epoch, cosine decay, fixed 20 epochs, final checkpoint evaluated | Avoids selecting on a saturated metric |
| Batch size | 32, mixed precision | As v1; fits a T4 |
| Loss | Cross-entropy with inverse-frequency class weights, in every condition | As v1; keeps the loss constant across conditions |
| Seeds | 41, 42, 43 | Continuity |

**Learning-rate check (task 3.02; set-up accepted 2026-12-09).** Each of the
five models is trained with seed 41 and the C0 recipe at 3e-5, 1e-4 and 3e-4
(15 runs), for 10 epochs with the same warm-up and cosine schedule compressed
to 10 epochs, to keep the check to about a quarter of the baseline cost. Only
PlantVillage validation is evaluated; no external set is touched. The chosen
value is the one with the lowest validation loss at the final epoch; a run
whose loss becomes non-finite is recorded as failed and cannot be chosen. The
choice is fixed for that model in every condition. The check runs are not
reused as baselines, because the baselines train for 20 epochs. Runs are
identified `lrcheck-C0-<model>-s41-lr<value>`.

**Result (Kaggle, 2026-12-09; `results/v2/lrcheck/`).** All 15 runs completed;
none diverged. Final PlantVillage validation loss:

| Model | 3e-5 | 1e-4 | 3e-4 | Chosen |
| --- | --- | --- | --- | --- |
| ResNet50 | 0.0362 | 0.0217 | **0.0099** | 3e-4 (edge of range) |
| ConvNeXt-Tiny | 0.0191 | **0.0120** | 0.0135 | 1e-4 |
| ViT-Small/16 | **0.0108** | 0.0145 | 0.0221 | 3e-5 (edge of range) |
| Swin-Tiny | 0.0112 | **0.0073** | 0.0089 | 1e-4 |
| EfficientNet-B0 | 0.0586 | 0.0228 | **0.0130** | 3e-4 (edge of range) |

Three choices lie at the edge of the tried range, so a better value may lie
outside it. The range is not extended: every model had the same three
candidates, which is the equal-tuning condition this check exists to meet, and
extending it for some models only would break that. Validation accuracy was
0.979 to 0.997 in every run, and each loss comes from one seed, so the
differences between neighbouring values are small. Both points are stated as
limitations.

Label smoothing and dropout, which Gui et al. use, are deliberately left out of
C0 to C2 so that they cannot masquerade as an effect of the augmentations.

## 7. Conditions

**Accepted (DEC-011, 2026-11-12, amending DEC-005):** four conditions arranged
as a ladder on all four core models, run in order so that each completed rung
can be reported on its own.

| Condition | Adds | Runs |
| --- | --- | --- |
| C0 | Resize and flips only | 12 (+3 reference model) |
| C1 | Rotation up to 45°, random greyscale (p = 0.1), colour jitter (brightness, contrast, saturation 0.4; hue 0.2): the "basic data augmentation" of Gui et al., values from their released code | 12 |
| C2 | Background replacement and leaf resizing | 12 |
| C3 | Auxiliary species head and channel orthogonal constraint | 12 |
| Ablation | Background replacement only; leaf resizing only, on C1 (ResNet50 and ViT-Small; ConvNeXt-Tiny and Swin-Tiny added by the DEC-011 amendment of 2026-12-15) | 24 |
| Feature-level ablation (task 5.14) | Species head only; orthogonal constraint only, each on C2, all four models (DEC-016); run whatever C3 shows, as quota allows; dropped first if compute runs short | 24 |

What each comparison identifies: C1 minus C0, the effect of ordinary
augmentation; C2 minus C1, the joint effect of the two leaf-aware augmentations;
C3 minus C2, what the feature-level methods add once those augmentations are
present; the ablation, each augmentation alone; the feature-level ablation,
each feature-level method alone on top of C2. Interactions beyond these are
not identified.

## 8. Method definitions (C2 Implemented; C3 Accepted 2026-12-15, DEC-016)

Source: Gui et al. (2021), full text and released code read
(`papers/gui2021-fpdr.md`). Design notes: `c2-design.md` and `c3-design.md`
(version 2, after the independent review
`../reviews/2026-12-12-c3-design-astra.md`).

| Method | Paper | Released code | This study |
| --- | --- | --- | --- |
| Background replacement | Leaf mask from the segmented image by an HSV threshold and a morphological opening; paste onto one of 9 backgrounds; probability 0.3; segmented images are the training input | As the paper; backgrounds in the repository | Mask from the upstream segmented image with interior holes filled so dark lesions are kept; composite the **colour** image's leaf onto a background; backgrounds from a source independent of every test set; mask quality checked on a fixed sample |
| Leaf resizing | Resize 0.5 to 2.0 times, paste on a 448×448 black canvas, crop a box of 0.3 to 1.0 of the input size, resize to 224 | `RandomResizedCrop(scale=(0.5, 1.0))`; the paste-and-crop class is commented out | Implement the paper's description; record that the released code differs |
| Species head | Linear head on pooled third-stage features, cross-entropy with label smoothing 0.1, 14 species, weight 1 (Eq. 2) | As the paper; dropout before the linear layer (the text puts it after) | One linear layer (PyTorch default initialisation, bias, no dropout) on the globally averaged raw output of the stage ending at stride 16, 3 crops, inverse-frequency crop weights from the training split, weight 1.0, no smoothing. Layers below |
| Orthogonal constraint | Cosine similarity between the C channel maps of the last feature map; loss is the largest off-diagonal value (Eq. 1); weight 0.1 (section 3.1) | Computes a 49×49 matrix over spatial positions, not C×C over channels | Channels, as the text. Per image: channels with norm ≤ 1e-6 left out, the rest unit length; **mean squared cosine** over distinct valid pairs (an adaptation, DEC-016); images with fewer than two valid channels give 0; batch mean over images; weight 0.1, not tuned; float32 outside mixed precision. The paper's largest \|cosine\| is logged every epoch, never trained on |

**C3 layers (DEC-016).** Raw outputs, intermediate normalisation off; for
ViT-Small, patch tokens only (no class token) for both additions. The disease
head receives the model's usual final features unchanged.

| Model | Species head input | Constraint input (channels × positions) |
| --- | --- | --- |
| ResNet50 | `layer3`, 1024 × 14 × 14 | `layer4`, 2048 × 49 |
| ConvNeXt-Tiny | `stages.2`, 384 × 14 × 14 | `stages.3`, 768 × 49 |
| Swin-Tiny | `layers.2`, 384 × 14 × 14 | `layers.3`, 768 × 49 |
| ViT-Small/16 | block 10 of 12 (`blocks.9`), 384 × 196 | `blocks.11`, 384 × 196 |

**C3 total loss:** L = L_disease + 1.0 · L_species + 0.1 · L_orthogonal. The
disease loss, optimiser, learning rates, schedule, epochs, batch size, seeds
and augmentation are those of C2. Label smoothing, backbone freezing and
dropout are not added, so that C2 to C3 changes only the two methods.

**C3 evaluation.** The disease head only, through the same paths as C0 to C2.
The saved final checkpoint is the plain 15-class model. The species head is
run on PlantVillage validation only (crop accuracy and per-crop recall) and
never on an external test set. External crop accuracy is the one derived
from the disease head.

Auxiliary species classification is a second training objective. It is not a
crop-first pipeline, and no model receives the crop identity at test time.

## 9. Evaluation and statistics (Accepted 2026-12-09)

- **Test transform:** resize the shorter side to 224 (bicubic), centre-crop
  224×224, normalise. No augmentation. The same transform for every model and
  dataset. (v1 stretched images to a square; PlantVillage images are square, so
  this changes nothing there.)
- **Saved per run:** logits for every test image of every evaluation set, keyed
  by image path and manifest hash; the checkpoint and its SHA-256.
- **Metrics:** macro-F1 (primary), accuracy, per-class precision, recall, F1 and
  support, confusion matrix.
- **Across seeds:** mean and sample standard deviation of each metric.
- **Intervals:** paired bootstrap, 10,000 resamples, stratified by class;
  PlantVillage resamples leaf groups, external sets resample source images.
  Each resample averages the metric over the three seeds.
- **Pre-declared comparisons:** the gap for each model at C0; each rung of the
  ladder against the one below, per external set; the transformer pair against
  the CNN pair at C0; the vision-language model against the fine-tuned models.
  Holm correction applies wherever a significance statement is made.
- Three seeds describe training variation only; they do not make test images
  independent, and no significance claim rests on seeds alone.

## 10. Vision-language comparison (Accepted in outline)

- One frozen CLIP-style checkpoint (ViT-B/16), zero-shot, on exactly the
  evaluation sets and class rules of section 4. A second, biology-specific
  checkpoint (BioCLIP) is optional.
- Two prompt sets, both fixed and committed before any external evaluation:
  a class-name template, and the per-class descriptions published with the
  PlantWild baseline (Wei et al., 2024), screened by a written rule for healthy
  classes whose descriptions mention disease.
- No fitting of any kind: no few-shot examples, no prompt tuning, no fine-tuning.
- Pipeline check before use: reproduce a published zero-shot figure on the full
  27-class PlantDoc label set.
- Stated limits: web-sourced test images may be in the model's pretraining data;
  similarity scores are not calibrated probabilities; a ViT image encoder means
  this is not a third architecture family.

## 11. Uncertainty, calibration and attribution (Accepted, DEC-012)

- Calibration from saved logits: expected calibration error, negative
  log-likelihood, Brier score; temperature fitted on PlantVillage validation.
- Uncertainty: single-model confidence and the three-seed ensemble; error
  against coverage on each evaluation set. Monte Carlo dropout is not part of
  the core; it is an optional comparison (task 7.06) that needs a dropout layer
  trained into every model.
- Attribution: Grad-CAM for CNNs and a transformer-compatible method, on a
  sample chosen by rule (not by inspecting errors). On PlantVillage, the share of
  attribution falling inside the leaf mask gives a number for "looking at the
  leaf" at no annotation cost. Attribution maps illustrate; they do not prove
  correct reasoning.

## 12. Run records (Accepted)

Every run writes, under an experiment identifier that is part of every output
path: model and weight identifier; condition; seed; full hyperparameters;
library versions; GPU; code commit and whether the tree was clean; split
manifest hash; training history; checkpoint path, size and SHA-256; per-image
outputs; wall-clock time. Smoke runs use a `smoke-` identifier and a separate
folder.

## 13. Threats to validity

| Threat | Handling |
| --- | --- |
| Same-leaf leakage in PlantVillage | Split v2; residual reliance on contiguity for 12% of images stated |
| Label noise in external sets (PlantDoc authors acknowledge it; conflicting-label duplicates exist) | Pre-declared exclusion rules; per-class reporting |
| Web-sourced tests overlap one another or PlantVillage | Duplicate screening across all sets before use |
| "Field" overstated: PlantDoc and Field-PV are internet images | Described as external web images; camera-captured potato sets reported separately |
| Small external classes | Support reported; intervals; minimum-support rule |
| Different pretraining recipes | ImageNet-1k only for all; limit stated |
| Selection on saturated validation | Fixed schedule, final checkpoint |
| Many comparisons | Small pre-declared family; Holm correction |
| Vision-language contamination | Stated; one post-2021 camera-captured set as a cleaner check |
| Single source domain | Conclusions limited to PlantVillage-trained models |

## 14. To settle before the first baseline run

The parts of this protocol still marked Proposed are settled by these checklist
tasks, in `docs/checklists/`:

| Open item | Task |
| --- | --- |
| Minimum class support (section 4) | 1.14 |
| The five weight identifiers load; checksums recorded (section 5) | 2.01, 2.02 |
| Epochs, learning-rate values, weight decay, bootstrap settings (sections 6, 9) | 3.01, 3.02 |
| Method definitions for each architecture (section 8) | 5.01 |
| Vision-language library, checkpoint and prompts (section 10) | 6.01, 6.02 |

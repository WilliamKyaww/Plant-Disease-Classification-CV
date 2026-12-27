# C3 design: species head and channel orthogonal constraint

- **Status:** Version 2, **accepted** by the owner (DEC-016; his decisions are
  dated 15 December 2026 and were recorded on 27 December 2026).
  **Implemented** in `src/c3.py` and `src/train_v2.py` (tasks 5.08 and 5.09,
  with tests). Smoke run S-C3 passed on 27 December (`EVIDENCE.md`); the 12
  C3 runs were launched the same evening (training kernel version 10). No C3
  result exists yet.
- **History:** version 1 (12 December 2026, commit `180e59b`) was reviewed by
  Astra 6.3 (`docs/reviews/2026-12-12-c3-design-astra.md`). This version
  follows the review's Resolution and the owner's decisions. Nothing in this
  note was chosen by looking at PlantDoc or Field-PV results.
- **Source:** Gui et al. (2021), sections 2.5 to 2.7 and 3.1, Eq. 1 to 3,
  Fig. 3 and Fig. 6 (full text read); released code `models_load.py` and
  `main.py` at commit `58e393c` (inspected). Reading notes:
  `docs/research/papers/gui2021-fpdr.md`.
- **Checked locally (timm 1.0.25, CPU, random weights):** the feature shapes
  below. For all four models, the training path's disease logits equal the
  plain forward exactly (`tests/test_c3.py`). Kaggle uses timm 1.0.30, so
  every C3 run repeats this check at start-up and records the largest
  difference (`forward_check_max_abs_diff`).

C3 is C2 **plus** two training-only additions. C2 is the C1 augmentation with
background replacement and leaf resizing, unchanged.

1. **Species classification task (SCT):** a second head predicts the crop
   (pepper, potato or tomato) from mid-network features.
2. **Channel orthogonal constraint (COC):** a loss that pushes the channels
   of the last feature map to respond to different patterns.

At evaluation the model is the same 15-class disease classifier as C0 to C2,
so the prediction space and all scoring rules are unchanged.

## 1. What the paper says

| Item | Paper (text) | Released code |
| --- | --- | --- |
| Species head input | Pooled third-stage features of ResNet50 (1024-d) | As the text |
| Species head | Linear layer, dropout **after** it (section 2.6; Fig. 3 shows no dropout) | Dropout **before** the linear layer |
| Species classes | 14 PlantVillage species (section 3.1) | As the text |
| COC features | Last feature map, 2048 × 7 × 7, reshaped to 2048 channel vectors of length 49 | Same feature map |
| COC similarity | 2048 × 2048 cosine similarity between channels (Eq. 1, Fig. 6) | Each channel map normalised, then `bmm(transpose(w), w)` (`models_load.py:300–303`): a 49 × 49 matrix between **spatial positions**, not channels |
| COC loss | Largest off-diagonal similarity (Eq. 1); no batch rule, no absolute value | Largest off-diagonal entry of the 49 × 49 matrix; mean over the batch (`models_load.py:322–332`) |
| Total loss | L_disease + L_species + α·L_channel (Eq. 2); α = 0.1 (section 3.1) | As the text |
| Classification losses | Cross-entropy with label smoothing 0.1, spread over the other K − 1 classes (Eq. 3) | Smoothing spread over all K classes |
| Other | Backbone frozen for 3 epochs; Adam; 200 epochs | Lowest-training-loss checkpoint kept |

The paper defines both methods only for ResNet50.

## 2. Definitions (accepted, DEC-016)

### 2.1 Species head (all four models)

- **Labels:** the crop of each class, from `src/utils.py` (15 classes → 3
  crops; labels 0–1 pepper, 2–4 potato, 5–14 tomato). Training split v2:
  tomato 11,041, pepper 1,713, potato 1,496 images.
- **Input:** the raw output of the stage that ends at stride 16 (14 × 14),
  with intermediate normalisation off, averaged over all positions. For
  ViT-Small it is the patch tokens only; the class token has no image
  position.
- **Head:** one linear layer, features → 3, with bias, no dropout. It uses
  PyTorch's default initialisation and is built **after** the seeded base
  model, so the backbone and disease head start exactly as in C0 to C2 for
  the same seed.
- **Loss:** cross-entropy with inverse-frequency crop weights N / (3 × n_crop)
  from the training split only: pepper 2.773, potato 3.175, tomato 0.430. The
  batch loss is the weighted mean (the sum of the targets' weights is the
  denominator, as for the disease loss). There is no label smoothing.
  Weight 1.0 (Eq. 2).

| Model | Species-head input (`forward_intermediates` index) | Depth at that point |
| --- | --- | --- |
| ResNet50 | `layer3` (3), 1024 × 14 × 14 | 13 of 16 blocks |
| ConvNeXt-Tiny | `stages.2` (2), 384 × 14 × 14 | 15 of 18 blocks |
| Swin-Tiny | `layers.2` (2), 384 × 14 × 14 | 10 of 12 blocks |
| ViT-Small | block 10 of 12, `blocks.9` (9), 384 × 196 patch tokens | 10 of 12 blocks |

ViT-Small has no stages. Block 10 is chosen by depth alone: the three
hierarchical models end their third stage at 81 to 83% of their depth, and
block 10 of 12 is at 83%.

### 2.2 Channel orthogonal constraint (all four models)

- **Features:** the raw output of the last stage or block, before the
  classifier's own pooling and normalisation:

| Model | COC features (index) | Channels × positions |
| --- | --- | --- |
| ResNet50 | `layer4` (4), after ReLU, so ≥ 0 | 2048 × 49 |
| ConvNeXt-Tiny | `stages.3` (3), signed | 768 × 49 |
| Swin-Tiny | `layers.3` (3), before the final norm, signed | 768 × 49 |
| ViT-Small | `blocks.11` (11), patch tokens, before the final norm, signed | 384 × 196 |

- **Per image:** take the features as a matrix F of C channels by P
  positions. Leave out channels whose Euclidean norm is 1e-6 or less, and
  scale the remaining m to unit length (rows u_i). The loss is the **mean
  squared cosine over distinct valid pairs**, the sum over i ≠ j of
  (u_i · u_j)² divided by m(m − 1). An image with fewer than two valid
  channels contributes a zero (still differentiable). These images are
  counted.
- **Batch:** the mean over images, each with equal weight, including in a
  short last batch.
- **Computation:** float32, with autocast off. The identity
  ‖U Uᵀ‖²_F = ‖Uᵀ U‖²_F avoids the C × C matrix. The sum of squares of the
  smaller Gram matrix, minus the squared diagonal of U Uᵀ, gives the
  off-diagonal sum. For ResNet50 that is a 49 × 49 matrix per image, not
  2048 × 2048. A test checks the identity against the direct C × C
  computation, values and gradients (`tests/test_c3.py`).
- **Squared, so signs do not matter:** a cosine of −1 is as redundant as +1.
- **Channels, not positions:** the text, Eq. 1 and Fig. 6 are followed. The
  released code's position-wise matrix is reported as a difference in the
  source and not adopted.
- **Why the mean, not the paper's maximum (an adaptation, DEC-016):** the
  maximum passes a gradient to one pair of channels per image, out of about
  2.1 million pairs for ResNet50, and none when that pair is an exact
  duplicate. `tests/test_c3.py` shows both cases: the maximum's gradient is
  zero for duplicates, and the mean's is not. 2048 vectors in 49 dimensions
  cannot all be orthogonal. The Welch bound puts the lowest possible largest
  |cosine| at about 0.14 and the lowest possible mean squared cosine at about
  0.020 (ConvNeXt-Tiny and Swin-Tiny 0.019, ViT-Small 0.0025). Neither form is
  what the released code computes.
- **Logged, never trained on:** on every training batch, without gradient,
  per image: the paper's largest off-diagonal |cosine| (Eq. 1, with the
  absolute value), the mean |cosine| over valid pairs, the number of valid
  channels, and whether the image was degenerate. Epoch means go into the run
  history (`coc_max_abs_cosine`, `coc_mean_abs_cosine`, `coc_valid_channels`,
  `coc_degenerate_images`).

### 2.3 Total loss and training

L = L_disease + 1.0 · L_species + 0.1 · L_COC

| Item | C3 | Why |
| --- | --- | --- |
| L_disease | Class-weighted cross-entropy, as C0 to C2 | Only the two new parts change between C2 and C3 |
| L_species | Section 2.1 | Tomato is 77.5% of training images; same treatment as the disease loss |
| Weights | Species 1.0 (Eq. 2), COC α = 0.1 (section 3.1) | Paper; not tuned |
| Label smoothing | None | Not used in C0 to C2; adopting it would add a third change |
| Backbone freezing, dropout | None | Not used in C0 to C2 |
| Optimiser, learning rate, schedule, epochs, batch, seeds | Same as C2 (per-model learning rates from the check, 20 epochs, batch 32, seeds 41 to 43) | Same budget for every rung |
| Augmentation | C2, unchanged (`transforms_v2.train_transform("C3")` gives the same pixels as C2 for the same seed) | C3 is "C2 plus" |
| New head | Same learning rate and weight decay; in the optimiser from the start | As the disease head |

One backbone pass gives all three outputs during training. The forward pass
runs under mixed precision as before. The two extra terms are computed in
float32 outside autocast. Optimiser steps skipped by the gradient scaler are
counted per epoch (`skipped_steps`).

## 3. Evaluation

- **Disease head only**, on every evaluation set, through the same code paths
  as C0 to C2. The final checkpoint (`checkpoint_final.pt`) holds the plain
  15-class model under the usual `model` key, so `src/robustness.py`,
  `src/stress_backgrounds.py` and their hash checks read it unchanged. The
  species head stays in `checkpoint_last.pt` for resuming only.
- **Main comparison:** C3 against C2 on PlantDoc and Field-PV macro-F1
  (DEC-014 exclusions, minimum support 5, full 15-way prediction space),
  paired bootstrap with 10,000 resamples (external sets: images within
  class; PlantVillage: leaf groups within class), Holm across the 8 model ×
  set tests. Seed variation is reported separately as SD. Before scoring,
  each output file is checked against the hash and run identifier in its
  record. Each model must have seeds 41 to 43 exactly once per condition. A
  p-value with no resample across zero is reported as "p < 0.0001 (below the
  resolution of 10,000 resamples)", not as 0. A narrower gap can also come
  from a lower PlantVillage score; the tables give both scores.
- **Species head:** run on **PlantVillage validation only** (DEC-016). It
  reports crop accuracy and per-crop recall, beside the crop accuracy derived
  from the disease head on the same images. The logits are saved as
  `outputs/pv_val_species.npz` with their hash. It is never run on PlantDoc
  or Field-PV (`c3.predict_species` refuses any other set). Crop accuracy on
  the external sets is the existing disease-derived measure
  (`src/coarse_tasks.py`).
- **Logged during training, per epoch:** each loss term (`train_disease_loss`,
  `train_species_loss`, `train_coc_loss`) and their total (`train_loss` =
  `train_total_loss`), the species head's training accuracy, the
  diagnostics of section 2.2, skipped optimiser steps, and peak GPU memory.
- The same robustness and similar-colour stress tests as C2.

## 4. Runs and cost

- **Smoke run** (before the 12 runs): identifiers `smoke-C3-…`, PlantVillage
  validation only (`--eval-sets pv_val`; the Kaggle entry then stages no
  external data), the full training set, 2 epochs, all four models. It
  measures peak GPU memory, time per epoch, each loss term and the paper's
  largest value. On a fixed batch of 8 training images it also records the
  gradient norm of each weighted term on the shared backbone parameters, at
  the start and the end. That last check only shows that each term reaches
  the backbone; it is never used to set a weight.
- **C3** (task 5.13): 4 models × 3 seeds = 12 runs. About 10 hours of session
  time; C2 took 10.2 hours and the same CPU-bound augmentation sets the pace.
- **Task 5.14** (fixed before any C3 result, DEC-016): species head only and
  constraint only, each on C2, on all four models, seeds 41 to 43 (24 runs),
  whatever C3 shows, as quota allows. About 20 hours in two sessions. It is
  still the first item dropped if compute runs short.

## 5. Implementation requirements from the review, and where they are met

| Requirement (review finding) | Where | Test |
| --- | --- | --- |
| Species-head reading not on external sets (1) | `c3.predict_species` (PlantVillage validation only); `train_v2._species_on_validation` | `test_c3.TestC3Model.test_species_head_runs_on_plantvillage_validation_only`; `test_train_c3...test_record_holds_the_specification_and_every_loss_part` |
| Extra outputs in training mode only; 15 logits at evaluation; logit equality with the plain model for all four (2) | `c3.C3Model.forward` | `test_c3.TestC3Model.test_evaluation_gives_the_plain_model_logits_for_all_four` |
| Checkpoint readable by the existing loaders; strict reload; identical logits; a changed file rejected (3) | `train_v2._finish` saves `model.disease_model()` | `test_train_c3...test_c3_checkpoint_loads_through_the_robustness_loader`, `...test_record_holds_the_specification_and_every_loss_part` |
| Output hashes and run identifiers checked before scoring (3, general) | `score_external._check_output_file` | `test_score_external...test_outputs_must_match_the_record_hash_and_run` |
| Versioned C3 specification in `config.extra`, checked on resume; loss definitions, terms and total recorded; epoch checked against history; training and inference parameter counts; head registered before AdamW; resume restores both heads, optimiser, scheduler and scaler (4) | `c3.spec`, `RunConfig.__post_init__`, `train_v2.train_run` (`loss_extra`, `c3`, `ResumeStateError`) | `test_train_c3...test_resume_with_a_changed_specification_is_refused`, `...test_interrupted_run_restores_both_heads_and_the_optimiser`, `TestResumeState` |
| Threshold by exclusion; mean squared cosine; zero, tiny, opposite, orthogonal, duplicate and mixed-batch cases; diagnostics without gradient (5) | `c3.coc_loss`, `c3.coc_diagnostics` | `test_c3.TestOrthogonalLossByHand` |
| Identity instead of the C × C matrix; float32 outside autocast; skipped steps counted; peak memory and time measured on Kaggle (6) | `c3.coc_loss`; `train_v2._train_one_epoch` | `test_c3.TestOrthogonalLossIdentity`; smoke run S-C3 (peak 1.4 to 3.3 GB; 2 to 6% slower per epoch than C2; skipped steps only in epoch 1) |
| 5.14 rule fixed before results; smoke run with its own identifiers, PlantVillage validation only, no external staging (7) | DEC-016; `run_v2.needs_external` | `test_kaggle_entry...test_external_sets_are_staged_only_when_a_command_scores_them` |
| C3 registered in the runner, the transforms and the Kaggle entry; missing background manifest an error; C2 and C3 pixels identical for a seed; two loader workers kept (8) | `train_v2.CONDITIONS`, `transforms_v2.TRAIN_TRANSFORMS`, `run_v2.LEAF_AWARE` | `test_transforms_v2...test_c3_uses_exactly_the_c2_augmentation`, `...test_background_conditions_refuse_a_folder_without_its_manifest`, `test_kaggle_entry...test_c3_needs_masks_and_backgrounds` |
| Block 10, raw outputs, explicit indices, patch tokens only (9) | `c3.LAYERS`, `C3Model._intermediates` | `test_c3.TestC3Model` (shapes and positions) |
| Exact citations, dropout and smoothing differences, no dropout, default initialisation (10) | Sections 1, 2.1 and 6 | `test_c3...test_evaluation_gives_the_plain_model_logits_for_all_four` (build order) |
| Seeds 41 to 43 exactly once; p below resolution reported as such (12) | `compare_conditions.check_seeds`, `p_below_resolution` | `test_compare_conditions` |

## 6. Differences from the paper

| Paper | C3 here | Reason |
| --- | --- | --- |
| ResNet50 only | Four models; layer choice for ViT-Small by depth | Objective 4: adapt to transformers |
| 14 species | 3 crops | The 15-class subset has 3 crops |
| COC between channels (text) or positions (code) | Channels | Follows the text and the method's name |
| Largest off-diagonal similarity (Eq. 1) | Mean squared cosine over valid pairs; the largest \|cosine\| logged, not trained | Gradient through all redundant pairs, not one; signed features (DEC-016) |
| No threshold stated | Channels with norm ≤ 1e-6 left out | An all-zero channel has no direction |
| Label smoothing 0.1 (Eq. 3) | None | Keep C2 → C3 to two changes |
| Dropout on the species head (after it in the text, before it in the code) | None | Not used in C0 to C2 |
| Unweighted species loss | Inverse crop frequency | Imbalance (77.5% tomato); consistency with the disease loss |
| Backbone frozen 3 epochs; 200 epochs; Adam | As C0 to C2 | Same recipe for every rung |
| Settings partly chosen on Field-PV (section 3.5.4, Fig. 10) | Nothing chosen on any external set | Research integrity rule 4 |

## 7. Questions settled (version 1's open questions)

1. COC on channels or positions: **channels** (owner, DEC-016).
2. Largest value or mean of squares: **mean squared cosine**, with the paper's
   largest value logged every epoch (owner, DEC-016).
3. Species loss weighted or not: **weighted by inverse crop frequency**,
   training split only (owner, DEC-016).
4. ViT-Small layer and tokens: **block 10, patch tokens only** for both
   additions (owner, DEC-016).
5. Task 5.14: **fixed now**: both single additions on C2, all four models,
   24 runs, whatever C3 shows, as quota allows (owner, DEC-016).
6. Species head on external sets: **never**; PlantVillage validation only
   (owner, DEC-016).

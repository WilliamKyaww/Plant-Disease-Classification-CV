# C3 design: species head and channel orthogonal constraint

- **Status:** Proposed (2026-12-12), for the owner's agreement and an
  independent review (task 5.01). No C3 code exists yet. Nothing in this note
  was chosen by looking at PlantDoc or Field-PV results.
- **Source:** Gui et al. (2021), Sections 2.5 and 2.6, Eq. 1 to 3, Fig. 3 and
  Fig. 6; released code `models_load.py` (commit `58e393c`). Reading notes:
  `docs/research/papers/gui2021-fpdr.md`.
- **Checked locally:** the four timm models' intermediate feature shapes
  (`forward_intermediates`, timm 1.0.25 on the laptop; Kaggle uses 1.0.30).

C3 = C2 (C1 augmentation + background replacement + leaf resizing, unchanged)
**plus** two training-only additions:

1. **Species classification task (SCT):** a second classification head
   predicts the crop (pepper, potato or tomato) from mid-network features.
2. **Channel orthogonal constraint (COC):** a loss that pushes the channels
   of the last feature map to respond to different patterns.

Both are used only during training. At evaluation the model is the same
15-class disease classifier as C0 to C2, so the prediction space and all
scoring rules are unchanged.

## 1. What the paper says

| Item | Paper (text) | Released code |
| --- | --- | --- |
| Species head input | Pooled third-stage features of ResNet50 (1024-d) | As the text |
| Species classes | 14 PlantVillage species | As the text |
| COC features | Last feature map, 2048 × 7 × 7, reshaped to 2048 channel vectors of length 49 | Same feature map |
| COC similarity | 2048 × 2048 cosine similarity between channels | Each channel map normalised, then `bmm(transpose(w), w)`: a 49 × 49 matrix between **spatial positions**, not channels |
| COC loss | Largest off-diagonal similarity | Largest off-diagonal entry of the 49 × 49 matrix |
| Total loss | α·L_channel + L_species + L_disease, α = 0.1 (Eq. 2, 3) | As the text |
| Classification losses | Cross-entropy with label smoothing 0.1 | As the text |
| Other | Backbone frozen for 3 epochs; Adam; 200 epochs | Lowest-training-loss checkpoint kept |

The paper defines both methods only for ResNet50. The batch aggregation of the
COC loss (per image or per batch) is not stated.

## 2. Proposed definitions

### 2.1 Species head (all four models)

- **Labels:** the crop of each class, from the class mapping in `src/utils.py`
  (15 classes → 3 crops). Training split v2: tomato 11,041, pepper 1,713,
  potato 1,496 images.
- **Input:** the output of the stage that ends at stride 16 (14 × 14 tokens or
  positions), globally average-pooled, without any extra normalisation. This
  is the "third stage" of the hierarchical models, which is what the paper
  uses for ResNet50.
- **Head:** one linear layer, features → 3, newly initialised like the
  disease head.

| Model | Species-head input (from `forward_intermediates`) | Depth at that point |
| --- | --- | --- |
| ResNet50 | `layer3`, 1024 × 14 × 14 | 13 of 16 blocks |
| ConvNeXt-Tiny | `stages.2`, 384 × 14 × 14 | 15 of 18 blocks |
| Swin-Tiny | `layers.2`, 384 × 14 × 14 | 10 of 12 blocks |
| ViT-Small | output of block 10 of 12 (`blocks.9`), 384 × 196 patch tokens, class token excluded | 10 of 12 blocks |

ViT-Small has no stages: every block works on the same 14 × 14 grid. Block 10
is chosen because the three hierarchical models end their third stage at 81
to 83% of their depth, and block 10 of 12 is at 83%. The class token is left
out so the input is an average over image positions, as in the other models.

### 2.2 Channel orthogonal constraint (all four models)

- **Features:** the last feature map before pooling and before the
  classifier's own normalisation:

| Model | COC features | Channels × positions |
| --- | --- | --- |
| ResNet50 | `layer4` output (after ReLU, so ≥ 0) | 2048 × 49 |
| ConvNeXt-Tiny | `stages.3` output (signed) | 768 × 49 |
| Swin-Tiny | `layers.3` output (signed) | 768 × 49 |
| ViT-Small | patch tokens of block 12 (`blocks.11`) output, class token excluded (signed) | 384 × 196 |

- **Loss, for each image:** take the features as a matrix F (channels ×
  positions), scale each channel row to unit length (adding 1e-6 to the
  length so an all-zero channel stays zero), compute S = F Fᵀ (the cosine
  similarity of every pair of channels) and take the **largest absolute
  off-diagonal value**. The batch loss is the mean over images.
- **Absolute value:** ResNet50's features are never negative, so for it the
  absolute value changes nothing and the loss is the paper's. The other three
  have signed features; a similarity of −1 is as far from orthogonal as +1,
  so the absolute value is needed for "orthogonal" to keep its meaning.
- **Channels, not positions:** the paper's text and figure are followed, not
  the released code (which compares positions). The text is the published
  method and matches the method's name; the code difference is reported as a
  deviation of the source, not adopted.
- **Precision and memory:** computed in float32 outside mixed precision. For
  ResNet50 the similarity matrices take about 0.5 GB for a batch of 32, which
  fits on a T4.

### 2.3 Total loss and training

L = L_disease + 1.0 · L_species + 0.1 · L_COC

| Item | C3 | Why |
| --- | --- | --- |
| L_disease | Class-weighted cross-entropy, as C0 to C2 | Only the two new parts should change between C2 and C3 |
| L_species | Cross-entropy with inverse-frequency crop weights, computed on the training split as for the disease classes | Tomato is 77% of training images; same treatment as the disease loss (see open question 3) |
| Weights | species 1.0, COC α = 0.1 | Paper, Eq. 2 and 3; not tuned |
| Label smoothing | None | Not used in C0 to C2; adopting it would add a third change |
| Backbone freezing | None | Not used in C0 to C2 |
| Optimiser, learning rate, schedule, epochs, batch, seeds | Same as C2 (per-model learning rates from the check, 20 epochs, seeds 41 to 43) | Same budget for every rung |
| Augmentation | C2, unchanged | C3 is "C2 plus" |
| New head's learning rate | Same as the rest of the model | As the disease head |

## 3. Evaluation

- Disease head only, on every evaluation set, exactly as C0 to C2.
- Main comparison: C3 against C2 on PlantDoc and Field-PV macro-F1, paired
  bootstrap (10,000 resamples), Holm across the 8 model × set tests.
- Secondary, reported but not used for any choice: species-head accuracy on
  the external sets, against the crop accuracy read from the disease head
  (`src/coarse_tasks.py`).
- Logged during training: L_species, L_COC and the mean off-diagonal
  similarity per epoch, so it can be seen whether the constraint did anything.
- The same robustness and stress tests as C2.

## 4. Runs and cost

- C3: 4 models × 3 seeds = 12 runs (task 5.13). About 10 hours of session
  time (the C2 augmentation sets the pace; the extra losses add little GPU
  time).
- Optional, task 5.14: species head only and orthogonal constraint only on
  ResNet50 and ViT-Small (12 runs, about 8 hours). Decided after C3.

## 5. Implementation plan and tests (tasks 5.08, 5.09)

- A wrapper module around each timm model that returns disease logits,
  species logits and the COC feature map, using `forward_intermediates`; the
  disease logits must equal the plain model's for the same weights.
- `train_v2`: condition `C3`; the extra losses; their values in the run
  record.
- Every loader (`score_external`, `robustness`, `stress_backgrounds`) must
  build the C3 model, with the hash check unchanged.
- Tests:
  - the COC loss against a small example computed by hand, including a
    negative similarity and an all-zero channel;
  - the crop label of every class;
  - the species head is not used at evaluation;
  - gradients from the species loss reach the stage-3 features;
  - a C3 checkpoint loads and scores through every loader.

## 6. Differences from the paper

| Paper | C3 here | Reason |
| --- | --- | --- |
| ResNet50 only | Four models; layer choice for ViT-Small by depth | Objective 4: adapt to transformers |
| 14 species | 3 crops | The 15-class subset has 3 crops |
| COC between channels (text) or positions (code) | Channels, absolute value | Follows the text; signed features |
| Label smoothing 0.1 | None | Keep C2 → C3 to two changes |
| Unweighted species loss | Weighted (proposed) | Imbalance; consistency (open question 3) |
| Backbone frozen 3 epochs; 200 epochs; Adam | As C0 to C2 | Same recipe for every rung |
| Settings partly chosen on Field-PV | Nothing chosen on any external set | Research integrity rule 4 |

## 7. Open questions for the owner and the reviewer

1. **COC: paper text (channels) or released code (positions)?** Proposed:
   text.
2. **COC: largest off-diagonal value (paper) or mean of squared values?** The
   largest value gives a gradient through one pair of channels per image,
   which may make the constraint very weak. A mean would act on all pairs but
   is not the paper's method. Proposed: the paper's largest value, and report
   if it barely moves during training.
3. **Species loss: weighted or unweighted?** Proposed: weighted, like the
   disease loss. Unweighted would follow the paper more closely.
4. **ViT-Small: block 10 for the species head, patch tokens for COC?** The
   alternatives are block 9 (75% of depth) and including the class token,
   which is what ViT-Small's classifier actually reads.
5. **Run 5.14 (each part alone)?** Proposed: decide after C3.

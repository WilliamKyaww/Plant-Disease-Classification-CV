# Independent review of the C3 design

- **Reviewer and model (owner-supplied label)** — Astra 6.3, OpenAI, via the Codex extension.
- **Date** — 12 December 2026.
- **Scope** — C3 design note, phase 05 task 5.01. Proposed methods only. Section 1 was written before opening the draft or any review.
- **Repository evidence** — `d318a7f`. Read `AGENTS.md`, `STATE.md`, `DECISIONS.md` (DEC-004 and DEC-011), phase 05 checklist, relevant `EVIDENCE.md` entries, protocol §§4–9 and 12, `papers/gui2021-fpdr.md` and `c2-design.md` under `docs/research/`.
- **Code inspected** — `src/{models_v2,train_v2,transforms_v2,leaf_aug,robustness,score_external,stress_backgrounds,utils,compare_conditions}.py`, relevant parts of `data_v2.py`, `metrics_v2.py`, `kaggle_kernels/train_v2/run_v2.py` and `requirements.txt`. Checked intermediate features in local timm 1.0.25 and the [1.0.30 source](https://github.com/huggingface/pytorch-image-models/tree/v1.0.30/timm/models) corresponding to the reported C2 environment.
- **Primary sources** — Gui et al. (2021), local full-text PDF `gui2021_towards_automatic_field_plant_disease_recognition.pdf`, pages 3–6 for section 1, including visual checks of Figs 3 and 6 and Eqs 1–3. Inspected [FPDR models_load.py](https://github.com/PatrickGui/FPDR/blob/58e393c/models_load.py#L255-L399) and [main.py](https://github.com/PatrickGui/FPDR/blob/58e393c/main.py#L285-L353) at `58e393c`. No FPDR code executed.
- **Checks executed** — Git status, Poppler text extraction and in-memory page rendering, short `.venv` Python checks with bytecode disabled. Verified v2 training counts via the hash-checking loader, compared features and logits on one synthetic 224 × 224 input per model (CPU, PyTorch 2.9.1, timm 1.0.25, evaluation mode, `pretrained=False`) and checked gradients on three synthetic vectors. Training, pretrained behaviour, GPU memory and mixed precision remain unverified.
- **Draft and follow-up checks** — Read `docs/research/c3-design.md` (last change `180e59b`) and `docs/reviews/README.md` after saving section 1. Checked the roster and environment in the 12 C2 run records, `src/coarse_tasks.py`, `src/bootstrap.py`, the relevant functions in `src/compare_models.py`, and Gui et al. §§3.5.2 and 3.5.4 and Fig. 10 caption. Repeated the feature check with ViT block 10 and compared two squared-loss calculations and their gradients on synthetic matrices of all three sizes.

## 1. Independent answers

**Paper check.** The reading notes agree with §§2.5–2.7, Figs 3 and 6 and Eqs 1–2 on the two feature maps, channel axis, maximum and additive loss. Details compressed in the notes matter. §2.6 puts dropout **after** the species linear layer. Fig. 3 omits it and the released joint model puts it **before** the layer. Eq. 3 spreads smoothing over the other K−1 classes. The code spreads it over all K. Both losses use smoothing. The two values of 0.1 (smoothing and channel weight) and 14 species are specified in §3.1. Eq. 1 gives no batch rule or absolute value.

1. **Crop head — high confidence for the staged models, moderate for ViT.** Average the raw stage output over its 196 locations, then use one linear layer with bias and three logits. This follows the paper's third-stage pooling. ViT has no stage boundaries. Block 9 of 12 gives a reproducible three-quarter-depth analogue. Average patches only. The class token has no spatial location.

   | Model from DEC-004 | Crop input before averaging | Channel input before flattening |
   | --- | --- | --- |
   | ResNet50 | `layer3`, 1024 × 14 × 14 | `layer4` after ReLU, 2048 × 7 × 7 |
   | ConvNeXt-Tiny | `stages[2]`, 384 × 14 × 14 | `stages[3]`, 768 × 7 × 7, before head pooling |
   | ViT-Small/16 (DeiT) | `blocks[8]`, 196 × 384 | `blocks[11]` after final norm, 196 × 384 patches |
   | Swin-Tiny | `layers[2]`, 384 × 14 × 14 as returned in the intermediate list | `layers[3]` after final norm, 7 × 7 × 768 |

2. **Channel features — high confidence on axes, moderate on normalisation.** Use the unpooled final features returned to the disease head, in the table above. This respects each backbone's own final normalisation. For the penalty alone, put channels first and remove ViT's one prefix token. Keep all 197 tokens for its original head, which reads the class token.
3. **Signed features — high confidence.** For each image flatten to C channels by P positions. Outside autocast, use float32, exclude rows with Euclidean norm ≤ 0.000001, normalise the rest to unit length and square each pair's cosine. Opposite maps are as redundant as identical ones. Exclude self-pairs. Return a differentiable zero for fewer than two valid rows and count such images.
4. **Channel-wise — high confidence.** Eq. 1 and Fig. 6 compare rows. The release normalises rows then multiplies in reverse order (`models_load.py:300–303`), producing 49 × 49 position dot products. The position vectors themselves need not have unit length.
5. **Mean squared off-diagonal cosine — moderate confidence.** Average over valid distinct pairs. This deliberately changes the proposed §8 maximum and needs agreement. A maximum usually directs gradients to one pair. For (1,0,0), (1,0,0), (1,1,0), the absolute maximum was 1 with zero gradient. The mean squared cosine was 2/3 with gradient norm 2/3. The absolute maximum preserves Eq. 1 on ResNet, but exact duplicates can stall it. The mean can dilute the signal. Keep the coefficient at 0.1 and check its influence.
6. **Batch mean — high confidence.** Give each image equal weight, including in a short last batch. This keeps the scale independent of batch size and agrees with the release (`models_load.py:322–332`).
7. **Weight crop cross-entropy — moderate confidence.** Tomato supplies 77.5% of training images. Use 14,250 divided by three times the crop count, giving pepper 2.773, potato 3.175 and tomato 0.430 (rounded). Derive targets from `src/utils.py:47–88`, use the batch sum of target weights as denominator, and leave disease weights alone. This is an adaptation.
8. **Keep C2 fixed — high confidence.** Start afresh from the same ImageNet weights. Add crop loss at weight 1 and the channel loss at 0.1. Keep full fine-tuning, transforms, learning rates, schedule, seeds and final epoch. Omit extra dropout, smoothing, freezing and test-driven scheduling. Only the joint effect is identified.
9. **Fix before coding — high confidence on safeguards, GPU fit unverified.** Freeze the above choices, loss records, resume checks and inference format. A single float32 ResNet similarity tensor costs 512 MiB at batch 32, before gradients or temporary copies. Check peak memory, finite gradients and each term's separate contribution to shared weights on source-only smoke data. Resume both heads and all optimisation state. Export and hash a plain 15-class model, then verify strict reload and identical evaluation logits. Freeze choices before any test scoring.

## 2. Review

1. **Must fix — §§3, 5, lines 112–119, 143.** The proposed external crop-head accuracy requires running the head that the evaluation test forbids. `src/coarse_tasks.py:59–88` maps the winning disease class to a crop and has no auxiliary predictions. Drop the secondary external comparison. Retain that existing disease-derived measure and use per-crop recall on PlantVillage training data to diagnose the auxiliary head. Never feed crop labels or predictions into disease inference.

2. **Must fix — §5, lines 132–145.** Returning three outputs unconditionally breaks the single-tensor training, accuracy and prediction paths (`src/train_v2.py:312–347,453–457`). Use one backbone pass with extra outputs during training only. Retain disease accuracy, unweighted disease validation loss, deterministic evaluation and 15 logits. Compare with the plain model at identical weights in evaluation mode for all four architectures.

3. **Must fix — §5, lines 137–145.** Saving the wrapper under `model` would break the strict plain-model load after the hash check in `src/robustness.py:47–74`, also used by `src/stress_backgrounds.py:196–210`. `src/score_external.py:48–86` reads prediction archives and checks manifest hashes and path–label mappings only. Save the unwrapped disease model including its classifier under the existing final key, with run and weight identifiers, then hash that file (`src/train_v2.py:474–494`). Test strict reload, logit equality and rejection of a changed file. Check `outputs_sha256` and run identifiers separately before scoring because a different seed's predictions can pass the same manifest check.

4. **Must fix — §5, lines 135–136.** Logging two scalars leaves the recorded objective incomplete and permits a changed loss on resume. `src/train_v2.py:94–131,287–295,373–418,460–466` compares configuration, saves the whole training model and currently records only disease cross-entropy. Put a versioned specification of feature layers, normalisation, reduction, threshold, crop mapping, weights and coefficients in `config.extra`. Record counts, actual loss definitions, components and total. Check the saved epoch against history before resuming. The two files are written separately. Preserve the base pretrained configuration and distinguish training and inference parameter counts (`src/models_v2.py:83–96`). Register the head before constructing AdamW. Test interruption with both heads, optimiser, scheduler and scaler restored, and reject changed specifications.

5. **Must fix — §§2.2, 3, 5, 7 Q2.** Adding 0.000001 to every norm changes every non-zero cosine and can amplify gradients near zero. The maximum can stall even at 1 (independent answer 5), and signed averages can conceal opposite responses. I still recommend **mean squared cosine**, subject to owner agreement as a departure from proposed protocol §8. Keep 0.1 fixed. Its effect can differ from the maximum’s. Full orthogonality is impossible when active channels outnumber positions. Use answer 3's valid rows, count each pair once and average images equally. Check zero, tiny, opposite, orthogonal and duplicate maps, plus a mixed batch. Log per-image active counts and mean absolute similarity on a small fixed sample without tracking gradients. Compare isolated weighted gradient norms on shared parameters on a fixed training batch. Loss movement alone cannot establish effect.

6. **Must fix — §§2.2, 4, lines 91–93, 124–126.** The 512 MiB estimate covers one tensor. Whether training fits on a 16 GB T4 and finishes in ten hours remains unverified. For the mean squared cosine with m valid unit rows in F, the sum of squared entries of FᵀF equals that of FFᵀ. Subtract the sum of squares of the diagonal of FFᵀ and divide by m(m−1). This needs only a 49 × 49 matrix for ResNet. Taking its maximum as in FPDR would break the equivalence. My float32 checks matched direct values and gradients within 0.000001. Test this identity alongside the hand calculation. Measure peak memory and time through backward and optimiser steps at batch 32. Check for skipped optimiser steps as the scheduler advances regardless. Disable autocast around the entire float32 calculation (`src/train_v2.py:308–309,335–343`).

7. **Must fix — §§3–5, 7 Q5.** Deciding 5.14 after seeing external gains or losses risks test-driven selection. Commit now to **both single additions on C2** for ResNet50 and ViT-Small if the free budget covers all 12 optional runs after required work, otherwise defer both. Record this before external scoring. The paper compared stages on Field-PV (§3.5.4, Fig. 10). Justify ours by architecture alone. Earlier decision-making is unverified. Use separate smoke identifiers, `--eval-sets pv_val` and disable external staging. Smoke defaults include both external sets (`src/train_v2.py:60–62,576–579`, `kaggle_kernels/train_v2/run_v2.py:33,140–145`).

8. **Must fix — §§2.3, 5.** C3 is missing from condition, transform and launch checks (`src/train_v2.py:60,517–523`, `src/transforms_v2.py:72–106`, `kaggle_kernels/train_v2/run_v2.py:147–159`). Register it in all three. Require the same verified masks and 123 training backgrounds. Without the manifest the transform can include stress photos. Preserve C2’s two workers, retain the missing-mask fallback (`src/leaf_aug.py:135–141`) and compare seeded C2 and C3 pixels.

9. **Should consider — §§2.1–2.2, 5, 7 Q4.** I now favour **block 10** over my block 9. The verified depths 13/16, 15/18 and 10/12 make 10/12 a closer match. I now prefer the draft’s raw final blocks for the constraint. That isolates the block outputs from the different normalisation choices in the classifiers. Use explicit index lists `[3, 4]`, `[2, 3]`, `[2, 3]`, `[9, 11]` in draft table order, with intermediate normalisation off and no early stop. ViT's 384 × 196 is a flattened view. Default intermediates are channels-first and already exclude the class token. Use patches alone for both additions. Their gradients can still reach parameters shared with the class token. Pass the separate final return unchanged to the original head. Swin returns normalised channels-last features and ViT returns 197 normalised tokens. Local logits matched exactly (timm 1.0.25 `resnet.py:693–716`, `convnext.py:556–580`, `swin_transformer.py:936–951`, `vision_transformer.py:1087–1102,1124–1128`).

10. **Should consider — §§1, 2.3, 6.** Cite Eq. 2 for the sum, §3.1 for 0.1 and Eq. 3 for smoothing. Record the smoothing and dropout differences in §1 above (`models_load.py:263–273,362–399`). Explicitly omit dropout and state the auxiliary initialisation. The models' disease heads initialise differently (local timm `resnet.py:606–619` and `convnext.py:632–646`). I suggest PyTorch’s default linear initialisation with bias after constructing the seeded base model (`src/train_v2.py:373–381`).

11. **Fine as is — §§2.2–2.3, 7 Q1 and Q3.** Keep **channels**, the per-image then batch mean and **inverse-frequency crop weights**. The training counts agree with the frozen split. Specify the weighted denominator in answer 7 and use training labels only (`src/train_v2.py:228–233,378–380`). Keep the original disease loss and fixed schedule. The paper leaves batch reduction unspecified. The release takes a mean (`models_load.py:322–332`).

12. **Should consider — §3, lines 113–114.** Keep 10,000 paired resamples and Holm correction across eight external macro-F1 comparisons. `src/compare_conditions.py:36–96` intersects available models and averages available runs without enforcing seed completeness. Require seeds 41–43 exactly once per model per condition. Keep DEC-014 and minimum support of five. Match source labels to the 12 PlantDoc or 15 Field-PV classes and predict over all 15 outputs. Pair class-stratified images externally and leaf groups at source. Report seed variation separately. Holm applies to external changes only. Describe the empirical bootstrap tail calculation at line 83 and flag zero tail counts as below simulation resolution. A narrower gap can also reflect worse source performance.

## 3. Verdict

ready after the must-fix items

## Resolution

- **Author:** Kiro (Claude Opus 5.5), author of the draft, 12 December 2026.
- **Checks run for this response:** C2 run records (`results/v2/c2/runs`):
  `BackgroundReplace(p=0.3, backgrounds=123)` recorded, so C2 trained on the
  train split only; `evaluation` holds output hashes. `src/bootstrap.py`
  already resamples whole leaves within each class at source and single images
  within each class externally. `src/transforms_v2.py:81-87` falls back to
  every file in the folder when no manifest exists. Astra's identity for the
  mean squared cosine (‖FFᵀ‖²_F = ‖FᵀF‖²_F) checked by hand.
- **Decisions marked "owner"** wait for William's agreement. Nothing is
  implemented until he agrees and the note is revised.

| # | Response | Summary |
| --- | --- | --- |
| 1 | **Accept, with a change (owner)** | The draft does contradict itself: section 3 reports an external species-head accuracy that section 5 says is never computed at evaluation. Drop the external species-head reading. Report the head's crop accuracy on **PlantVillage validation** instead (not training data, as Astra suggests: training accuracy says little). Keep the existing disease-derived crop accuracy (`coarse_tasks`) for the external sets. |
| 2 | **Accept** | Extra outputs only in training mode; evaluation returns the 15 disease logits through the same paths as C0 to C2. Test logit equality with the plain model at identical weights for all four models. |
| 3 | **Accept** | Save the plain disease model (backbone and disease head) under the existing `model` key and hash that file, so every existing loader works unchanged; keep the species head only in `checkpoint_last.pt` for resuming. Checking `outputs_sha256` and run identifiers before scoring is a general hardening that applies to every condition; added to the C3 work because it is cheap. |
| 4 | **Accept** | A versioned C3 specification in `config.extra` (layers, normalisation, reduction, threshold, crop mapping, weights, coefficients), checked on resume like the rest of the configuration; per-epoch loss components and total in the history; resume test with both heads, optimiser, scheduler and scaler. The epoch-against-history check is reasonable because checkpoint and record are written separately. |
| 5 | **Partly accept (owner)** | **Threshold:** accept. Excluding rows with norm ≤ 1e-6 is cleaner than adding 1e-6 to every norm (the effect on normal rows is negligible, but exclusion is exact). **Reduction:** the central decision; see "COC reduction" below. My recommendation is the mean squared cosine, **with the paper's maximum logged every epoch as a diagnostic**. **Gradient-norm comparison on a fixed batch:** accept for the smoke run only, as a check that the term does anything; it must not be used to tune α. |
| 6 | **Accept** | Use the identity, so ResNet50 needs a 49 × 49 matrix instead of 2048 × 2048. Measure peak memory and time on a Kaggle smoke run (PlantVillage validation only). Count optimiser steps skipped by the gradient scaler. Whole COC calculation in float32 outside autocast. |
| 7 | **Accept (owner)** | Pre-declare the rule for task 5.14 now: run **both** single additions (species head only, constraint only, each on C2) on ResNet50 and ViT-Small if the remaining weekly quota covers all 12 runs once C3 and its tests are done; otherwise defer both. On this week's quota (30 h, C3 about 12 h with its tests) it would run. Smoke runs with their own identifiers and `--eval-sets pv_val`, no external staging. |
| 8 | **Accept** | Register C3 in `train_v2`, `transforms_v2` and the Kaggle entry. Additionally, make a missing background manifest an **error** for every leaf-aware condition (C2, A-BR, A-LR, C3) rather than a fallback, so the 55 stress photos can never enter training. C2 itself was not affected (123 recorded). |
| 9 | **Accept** | Block 10 for ViT-Small; raw block and stage outputs (no intermediate norm) for both additions; explicit indices `[3, 4]` ResNet50, `[2, 3]` ConvNeXt-Tiny and Swin-Tiny, `[9, 11]` ViT-Small; patch tokens only; the original head receives its usual final features unchanged. |
| 10 | **Accept** | Cite Eq. 2, Eq. 3 and section 3.1 exactly; record the paper's dropout and smoothing details and their differences from the code; state that no dropout is added and that the species head uses PyTorch's default linear initialisation after the seeded model is built. |
| 11 | **Agree** | No change. |
| 12 | **Accept** | Enforce exactly seeds 41 to 43 per model and condition in `compare_conditions` (a general hardening). Report p-values with no resample at or below zero as "p < 0.0001 (below the resolution of 10,000 resamples)" rather than 0. Note in the report that a narrower gap can also come from a lower source score; the tables already show both scores. Stratified, leaf-grouped resampling is already implemented. |

### COC reduction (findings 5 and 6; open question 2)

**For the maximum (the paper's Eq. 1).** It is the published definition, so
the method stays recognisably Gui et al.'s. Any change makes C3 "a constraint
inspired by" theirs, which weakens the replication claim.

**For the mean squared cosine.**

1. **The maximum acts on very little.** It passes a gradient to one pair of
   channels per image, out of about 2.1 million pairs for ResNet50 (2048
   channels), and that gradient vanishes when the pair is identical (Astra's
   example). 2048 vectors in a 49-dimensional space cannot all be orthogonal:
   the Welch bound puts the lowest possible largest |cosine| at about 0.14 and
   the lowest possible mean squared cosine at about 0.020 (ConvNeXt-Tiny and
   Swin-Tiny 0.019, ViT-Small 0.0025). *Correction (15 December):* an earlier
   version of this paragraph said the maximum "will sit near 1 for every
   image". That does not follow from the geometry; the bound is 0.14. That the
   maximum stays high in practice, because some pair among millions is close
   to a duplicate, is an expectation, unverified until the smoke run logs it.
   A null C3 result under the maximum would still say more about the
   reduction than about the idea.
2. **Neither version reproduces what produced the paper's numbers.** The
   released code computes the similarity between positions, not channels. If
   that code produced the reported results (unverified), the published
   channel-wise maximum may never have been run. Faithfulness to the text is
   therefore already partial.
3. **It is a standard soft form of the same goal** (penalise all redundant
   pairs, not only the worst), and Astra's identity makes it cheaper.

**Recommendation:** the mean squared cosine over valid channel pairs, per
image, then the batch mean; α = 0.1 unchanged and not tuned. Record it as an
adaptation chosen before any C3 run, with the reasons above, and log the
paper's maximum every epoch so the report can show what the published form
would have measured. **Owner decision.** If William prefers the paper's
maximum, it is implemented as written and the expected weakness is stated in
advance.

### Decisions for the owner before implementation

1. COC reduction: mean squared cosine (recommended) or the paper's maximum.
2. Drop the external species-head reading; report its PlantVillage
   validation crop accuracy instead (recommended).
3. Task 5.14 rule, fixed before any C3 result: since the owner extended the C2
   ablation to all four models (DEC-011 amendment, 2026-12-15), the options are
   (a) ResNet50 and ViT-Small, (b) all four models, each whatever C3 shows, or
   (c) not at all. (b) recommended for symmetry with the C2 ablation.
4. Accept the remaining findings as implementation requirements.

After his decisions: revise `docs/research/c3-design.md` (version 2),
amend protocol section 8 and record the C3 definitions as a decision in
`DECISIONS.md`, then implement with tests and a Kaggle smoke run before the
12 C3 runs.

### Owner's decisions (William Kyaw, 15 December 2026; recorded 27 December 2026)

The owner accepted every recommendation, before any C3 code or result.
Recorded as DEC-016.

1. **Orthogonal constraint compares channels** (the paper's text), not
   positions (its released code).
2. **Reduction:** the mean squared cosine over valid channel pairs, per image,
   then the batch mean; α = 0.1, not tuned. Recorded as an adaptation with
   its reasons. The paper's largest |cosine| is computed and logged every
   epoch without being trained on.
3. **Species loss** weighted by inverse crop frequency (training split only).
4. **ViT-Small:** species head on block 10 of 12; patch tokens only, no class
   token, for both additions.
5. **Task 5.14** is fixed now, before any C3 result: species head only and
   constraint only, each on C2, on all four models with 3 seeds (24 runs),
   whatever C3 shows, as quota allows. This is option (b) above.
6. **The species head is never run on PlantDoc or Field-PV.** Its crop accuracy
   is reported on PlantVillage validation; the existing disease-derived crop
   accuracy is kept for the external sets.
7. **Astra's other findings are accepted as implementation requirements.** How
   each is met is listed in `docs/research/c3-design.md` section 5.
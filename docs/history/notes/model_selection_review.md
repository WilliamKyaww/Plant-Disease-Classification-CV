# Model Selection: Evidence and Retrospective Rationale

Reviewed: 2026-10-08

This review answers why the dissertation uses ResNet18, ResNet50, EfficientNet-B0, and ViT-Small, and why the set contains three CNNs and one transformer. It distinguishes the repository's historical evidence from explanations reconstructed now. A plausible justification does not establish what the author personally intended at the time.

## What the repository actually records

| Source | Evidence |
|---|---|
| [Original implementation plan](../plans/implementation_plan.md) | Phase 2 lists ResNet18 as the existing baseline, ResNet50 to investigate depth, EfficientNet-B0 for efficiency, and either ViT-Small or ViT-Base as the transformer. ConvNeXt-Tiny was an optional extra CNN. |
| [Revised implementation plan](../plans/implementation_plan2.md) | Narrows the list to the four models used today, including ViT-Small. Specifies three seeds per model, approximately 12 training runs, and a fallback to three models if ViT convergence or hardware cost becomes prohibitive. |
| [Edited execution plan](../plans/implementation_plan2_chatgpt_edited.md) | Retains the four-model set and explicitly prioritizes analysis depth over model breadth if ViT training cost is too high. |
| [Phase 2 execution checklist](../phase2/phase2_execution_checklist.md) | Dated 2026-03-02; locks the architectures to ResNet18, ResNet50, EfficientNet-B0, and `vit_small_patch16_224`. Its stated rationale concerns scope and comparability, rather than family-count balance. |
| [Change history](documentation.md) | Records approval of that set on 2026-03-02. A later 2026-03-14 entry records that the benchmark exceeded the original Colab account's GPU quota. |
| Git commit `189ee1baaf0e2edc0ed904cb769cfd8df94df4c5` | On 2026-03-02, the initial model registry already implements precisely these four models. Its code contains no explanatory comment about selecting Small over Base or choosing a 3:1 family ratio. |

The document sequence suggests that the current set was inherited from the planning process and then fixed for implementation. Some planning documents entered Git later, so their ordering is inferred from their version labels and content; Git does not independently establish when every planning discussion took place.

The review found no explicit record comparing a 3-CNN/1-transformer design against a 2-CNN/2-transformer design, rejecting a specific second transformer, or explaining the final choice of ViT-Small over ViT-Base. The external-AI handover describes each model's broad role, but is a later summary rather than evidence of a contemporaneous selection debate.

## Why ViT belongs in the experiment

The plans explicitly ask about CNN-versus-ViT performance and efficiency. A transformer comparator is therefore part of the research question. With only the three CNNs, the project would investigate CNN depth and efficiency without testing a transformer under the same dataset/evaluation workflow.

The model roles can be expressed as:

| Model | Role in this particular study |
|---|---|
| ResNet18 | Existing CNN baseline and a relatively compact reference. |
| ResNet50 | Deeper ResNet comparison, investigating whether greater depth helps under the selected protocol. This also changes capacity; it does not isolate depth alone. |
| EfficientNet-B0 | Alternative CNN design providing an efficiency comparison. |
| ViT-Small | Transformer comparator, allowing the selected attention-based model to be compared with the CNN candidates. |

## Why Small rather than Base: a plausible reconstruction

These reasons are defensible now, but were not found as a recorded historical decision:

1. **Compute and storage budget.** Official timm model cards list roughly 22.1 million parameters and 4.3 GMACs for a standard ViT-Small/16 classifier, versus 86.6 million parameters and 16.9 GMACs for ViT-Base/16. Small provides a substantially lower computational footprint. These are model-card figures, not measured training costs for this dissertation. Sources: [ViT-Small card](https://huggingface.co/timm/vit_small_patch16_224.augreg_in21k_ft_in1k), [ViT-Base card](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k).
2. **Capacity closer to an existing comparator.** The actual 15-class benchmark records approximately 21.67 million parameters for ViT-Small and 23.54 million for ResNet50. Their sizes are in a similar range, although the experiment is not strictly matched for parameters, compute, or pretraining.
3. **Practical integration.** The chosen timm model supports pretrained initialization and 224 x 224 inputs, fitting the shared pipeline. Base can also use 224 x 224 inputs, so image size alone does not explain choosing Small.
4. **Scope control.** The plans already budget for 12 repeated runs and later XAI/robustness work. Selecting a smaller transformer is consistent with the documented concern about ViT training cost and the preference for analysis depth.

The later Colab quota problem corroborates that compute constraints were real. It occurred after model selection and does not prove it was the original reason for selecting Small. Nor do the final results establish why the model was selected beforehand.

## Why three CNNs and one transformer?

The most plausible reconstruction is a study organized around complementary model roles: a baseline, a depth comparison, an efficiency comparison, and one transformer comparison. The plans do not describe equal numbers of architectures from each family as a design objective.

Under that interpretation, a 2-CNN/2-transformer design would use the same number of models and seeds, but change the questions covered. Replacing ResNet50 would remove the existing ResNet depth comparison; replacing EfficientNet-B0 would remove that particular compact CNN efficiency comparator. A second transformer could broaden transformer coverage, but equal counts alone would not establish a representative comparison of all CNNs and all transformers.

There is no evidence that a second transformer was tried and failed, that 2+2 was necessarily too expensive, or that three CNNs are inherently required. The current selection has a coherent retrospective rationale, but its original decision record is incomplete.

## What this design supports and what it leaves uncertain

The experiment supports a comparison of the four selected pretrained models under the recorded fine-tuning protocol on a frozen PlantVillage split. It does not support a general conclusion that the CNN family is superior to the transformer family.

There is only one transformer architecture. Three seeds estimate variation between repeated training runs of that architecture; they do not provide three independent transformer designs. A comparison of the best of three CNN candidates against one transformer also gives the CNN side more opportunities to produce a winning candidate. Reporting each model separately and acknowledging the selection limits is more informative than reducing the experiment to a family-wide winner.

The CNN and ViT learning rates differ (`3e-4` versus `1e-4`), and initialization comes from the libraries' pretrained model implementations. This is a comparison of models with their training configurations, not an experiment isolating architecture as the only changing factor. A second transformer would broaden coverage but would not eliminate these limitations.

The current results do not justify assuming that a larger ViT would necessarily perform better, or that Small was unsuitable: ViT-Small reached mean test accuracy of approximately 99.731%. Whether another transformer improves results is an empirical question.

## Suggested dissertation wording

The following is a proposed present-day methodological justification, not a quotation from an original decision log:

> The benchmark includes four pretrained architectures with complementary roles: ResNet18 as the baseline, ResNet50 to investigate the effect of a deeper ResNet, EfficientNet-B0 to examine an alternative efficiency-oriented CNN, and ViT-Small as a transformer comparator. ViT-Small provides a lower-compute alternative to ViT-Base within the available experimental budget. Three training seeds per architecture were used to characterize run-to-run variation. The model set was selected for these roles rather than equal representation of model families; consequently, conclusions apply to the evaluated models and protocol, with transformer-family coverage limited to one architecture.

Only present compute budget as the historical motivation if the author can confirm it. Otherwise, describe it as a practical property of the chosen model and acknowledge that the original rationale was not fully recorded.

For the existing dissertation, the defensible immediate step is to explain these roles and narrow family-wide claims. If broader transformer coverage becomes a priority, a separately documented additional model could be evaluated with the same frozen splits and three-seed protocol. Preserve the original 12-run benchmark as historical evidence and identify any extension separately. No model changes or new training were performed for this review.

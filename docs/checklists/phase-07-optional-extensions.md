# Phase 07: Optional Extensions

**Status:** Not started. **Target:** March 2027, only if phases 05 and 06 are
complete with time in hand.

## Objective

At most one or two further experiments that sharpen a finding of the core study.

## Why it exists

These were considered and deliberately left out of the core. They are listed so
that a choice among them is made on evidence, not on momentum.

## Dependencies

Phases 05 and 06 complete. Each item needs its own entry in `DECISIONS.md`
before work starts, stating the question it answers.

## Candidates (choose at most two)

- [ ] **7.01** *(optional)* Added field training data with a matched-size
      control. Needs PlantWild de-duplicated against every test set; a different
      regime from the core study.
- [ ] **7.02** *(optional)* LoRA against linear probing and full fine-tuning on
      the two transformers, reporting trainable parameters and cost.
- [ ] **7.03** *(optional)* ImageNet-21k against ImageNet-1k weights for
      ViT-Small.
- [ ] **7.04** *(optional)* Box-cropped PlantDoc leaves as a second evaluation
      view, to separate leaf scale from other shifts.
- [ ] **7.05** *(optional)* A faithful single-model reproduction of Gui et al.
      (segmented inputs, their optimiser and schedule) as an anchor.
- [ ] **7.06** *(optional)* Monte Carlo dropout with a trained dropout layer
      before the classifier and BatchNorm frozen, compared with the ensemble.

## Gate

- [ ] Chosen items `[x]`; the others moved to `BACKLOG.md` or left for future
      work in the report.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

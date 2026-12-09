# Phase 06: Comparison and Analysis

**Status:** Not started. **Target:** mid March 2027.

## Objective

The vision-language comparison (RQ4) and the analyses that support objective 5:
statistics, calibration, uncertainty, attribution and error analysis.

## Why it exists

The fine-tuned models' results need a reference point with no plant-specific
training, and the report needs intervals, error patterns and an account of how
far the models' confidence can be trusted.

## Dependencies

Phase 03 for the vision-language comparison, the linear probe and all C0
analyses. Phase 05 for analyses across the ladder.

## Tasks

### Vision-language comparison

- [ ] **6.01** Choose the library and checkpoint; record the dependency and its
      version in `DECISIONS.md`.
- [ ] **6.02** Prompt set A (class-name template) and prompt set B (published
      per-class descriptions, screened by a written rule) committed **before**
      any external evaluation.
- [ ] **6.03** Pipeline check: reproduce a published zero-shot figure on the
      full 27-class PlantDoc label set.
- [ ] **6.04** Zero-shot evaluation on every evaluation set under the
      matched-label rules.
- [ ] **6.05** *(optional)* A biology-specific checkpoint (BioCLIP) on the same
      sets.

### Diagnostics

- [ ] **6.06** Linear probe on frozen features for the four core models.

### Statistics

- [ ] **6.07** The pre-declared comparisons of `protocol.md` section 9 with
      paired bootstrap intervals and Holm correction.

### Calibration and uncertainty (DEC-012)

- [ ] **6.08** Expected calibration error, negative log-likelihood and Brier
      score per model and evaluation set; temperature fitted on PlantVillage
      validation only.
- [ ] **6.09** Single-model confidence against the three-seed ensemble: error
      against coverage on each evaluation set.

### Attribution and errors

- [ ] **6.10** Attribution maps for CNNs and transformers on a sample chosen by
      rule; on PlantVillage, the share of attribution inside the leaf mask.
- [ ] **6.11** Error analysis per class and per crop; recurring confusions;
      behaviour on healthy classes.

### Outputs

- [ ] **6.12** Every table and figure produced by a script from saved outputs.
- [ ] **6.13** `EVIDENCE.md` lists the analyses.

## Acceptance criteria

- [ ] Prompts and the prompt-screening rule carry a commit earlier than the
      first external vision-language evaluation.
- [ ] No analysis refits anything on external test data.
- [ ] Each figure and table can be regenerated from the saved per-image outputs.

## Gate

- [ ] All required tasks `[x]`.
- [ ] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

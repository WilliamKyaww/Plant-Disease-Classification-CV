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

### Healthy-or-diseased and crop readings (supervisor's suggestion, 10 December)

- [x] **6.14** Collapse the 15-way predictions to healthy or diseased and to
      crop, with no retraining. Evidence: `src/coarse_tasks.py`,
      `results/v2/c0/coarse_tasks.json` (C0).
  - Repeat for every later condition with the same script.

### Real-world tests (DEC-015; tiers A and B accepted 2026-12-10)

Tier A: digital simulation of real-world conditions.

- [x] **6.15** Corruption set fixed in advance: lighting (brightness, colour
      cast, shadow), blur (defocus, motion), sensor noise, JPEG compression,
      low resolution, framing (scale, offset, cut-off), each at five severities;
      applied to the PlantVillage test partition with a fixed seed.
      Evidence: `src/corruptions.py` (12 corruptions × 5 severities; tests in
      `tests/test_robustness.py`); run R-C0 in `EVIDENCE.md`.
- [x] **6.16** Background substitution at test time: PlantVillage test leaves
      composited onto real backgrounds, including similar-green ones (shares
      5.21).
      Evidence: runs S-BG1 (C0 to C2) and S-BG2 (C3, with C2 reproduced) in
      `EVIDENCE.md`; `results/v2/stress/`.
- [x] **6.17** Robustness curves per model and condition: macro-F1 against
      severity; area under the curve as one number per model.
      Evidence: runs R-C0, R-C1, R-C2, R-C3 and R-AB in `EVIDENCE.md`; curves
      `results/v2/robustness/{c0,c1,c2,c3}/robustness_curves_*.png` and
      `results/v2/robustness/ablation/four_models/`; the one number per model is
      the mean macro-F1 over all 60 corrupted settings (equivalent to the area
      under the severity curves, averaged).

Tier B: a real camera in the loop.

- [ ] **6.18** Recapture protocol written before photographing: which images
      (rule-based sample of PlantVillage test and Field-PV), phone model,
      distances, angles, lighting conditions, number of shots each.
- [ ] **6.19** Printed leaves photographed on real backgrounds (soil, grass,
      foliage), indoors and outdoors; same protocol.
- [ ] **6.20** Frozen manifest for the tier B photographs (hashes, source
      image, conditions); evaluation only, a separate regime from the web sets.
- [ ] **6.21** Tier B results per model and condition, with the stated limit
      that the leaf is a photograph of a photograph.

Tiers C and D: deferred until the owner has spoken to Derby College (DEC-015).

- [ ] **6.22** *(deferred)* Camera-captured real plants from a greenhouse
      source; diseased plants only if found naturally.
- [ ] **6.23** *(deferred)* Best model on a phone: on-device latency per photo,
      repeat-photo consistency, model size.

## Acceptance criteria

- [ ] Prompts and the prompt-screening rule carry a commit earlier than the
      first external vision-language evaluation.
- [ ] No analysis refits anything on external test data.
- [ ] Each figure and table can be regenerated from the saved per-image outputs.

## Gate

- [ ] All required tasks `[x]`.
- [ ] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

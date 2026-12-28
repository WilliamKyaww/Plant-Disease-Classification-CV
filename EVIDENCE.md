# Evidence

What verifiably exists in this repository: tested capabilities, data facts and
executed experiments. Plans, proposals and written-but-unrun configurations do
not belong here (see `docs/checklists/` and `docs/research/protocol.md`).

Last verified: 2026-12-27.

## Executed experiments

| ID | Experiment | Run | Status | Artefacts |
| --- | --- | --- | --- | --- |
| H-P2 | Historical benchmark, protocol v1: ResNet18, ResNet50, EfficientNet-B0, ViT-Small/16 × seeds 41, 42, 43 on split v1 | 2026-03-11 to 2026-03-14, Colab Tesla T4 | Executed; frozen as historical in-distribution evidence | `results/phase2/runs/<model>/seed_<n>/`, `results/phase2/leaderboard.csv`, `results/phase2/analysis/` |
| H-S44 | EfficientNet-B0 seed-44 product candidate | 2026-07-17 | Executed for the separate product; **not dissertation evidence**; archive and weights are outside this repository and were not verified here | `src/export_model_release.py`, `Google Colab/mvp_efficientnet_release_candidate.ipynb` |

Protocol-v2 experiments follow. Smoke runs (S-K1, S-C3) are code checks, not results.

### C0-1: C0 baselines, 2026-12-10 (first protocol-v2 result)

- Kernel version 3, code `fbfaae1` (clean); 2 × T4; PyTorch 2.11.0, timm 1.0.30
  (same as LR-1 and S-K1); session 4.0 hours for 7.2 hours of training.
- 15 runs: five models × seeds 41, 42, 43; C0; 20 epochs; learning rates from
  LR-1. All complete; checkpoint hashes re-checked after download; datasets
  verified on Kaggle (20,638, 1,023, 227).
- Scored by `src/score_external.py`: DEC-014 exclusions, minimum support 5
  (PlantDoc 12 classes and 1,015 images, Field-PV 15 classes and 221 images),
  full prediction space. Macro-F1, mean ± SD over seeds; gap with a 95%
  bootstrap interval (2,000 resamples, preliminary):

| Model | PlantVillage test (matched) | PlantDoc | Gap | Field-PV | Gap |
| --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.994 | 0.237 ± 0.010 | 0.757 [0.739, 0.776] | 0.330 ± 0.024 | 0.665 [0.627, 0.710] |
| Swin-Tiny | 0.995 | 0.207 ± 0.011 | 0.788 [0.770, 0.807] | 0.294 ± 0.062 | 0.701 [0.665, 0.744] |
| ViT-Small/16 | 0.995 | 0.207 ± 0.016 | 0.788 [0.769, 0.808] | 0.263 ± 0.017 | 0.732 [0.696, 0.775] |
| ResNet50 | 0.990 | 0.171 ± 0.021 | 0.819 [0.803, 0.836] | 0.268 ± 0.034 | 0.722 [0.682, 0.768] |

- EfficientNet-B0's three runs exist but are not reported (DEC-004 amendment).
- Accuracy (four core models): PlantDoc 0.23 to 0.30, Field-PV 0.36 to 0.41;
  PlantVillage test 0.99 to 1.00.
- The restricted prediction space changes macro-F1 by at most 0.003; removing
  all 23 shared photographs changes it by at most 0.010. Neither changes the
  ordering of models.
- Paired statistics (`src/compare_models.py`, 10,000 resamples, Holm across 6
  comparisons; `results/v2/c0/statistics.json`). Difference in macro-F1 gap,
  first group minus second (negative: first loses less):

| Comparison | PlantDoc | Field-PV |
| --- | --- | --- |
| Transformers (ViT-S, Swin-T) − CNNs (ResNet50, ConvNeXt-T) | +0.000 [−0.012, +0.013], Holm p = 1.00 | +0.023 [−0.005, +0.048], p = 0.32 |
| ViT-Small − ResNet50 | −0.031 [−0.050, −0.011], p = 0.009 | +0.009 [−0.034, +0.051], p = 1.00 |
| Swin-Tiny − ConvNeXt-Tiny | +0.031 [+0.013, +0.050], p = 0.004 | +0.036 [−0.003, +0.074], p = 0.29 |

  At C0 there is no family-level difference. On PlantDoc the two pairs point
  in opposite directions. The intervals reflect test-image sampling with seeds
  averaged; training variation across seeds is reported separately as SD.
- Coarse readings of the same predictions (`src/coarse_tasks.py`,
  `coarse_tasks.json`): healthy-or-diseased balanced accuracy on the external
  sets 0.58 to 0.74; sensitivity 0.73 to 0.99; specificity (healthy images
  called healthy) 0.17 to 0.70; crop accuracy 0.54 to 0.84. On PlantVillage all
  are 0.999 or 1.000 (four core models).
- Error pattern (mean confusion over the 12 core runs): Tomato Late Blight is
  predicted for 35% of PlantDoc and 53% of Field-PV images. Healthy tomato
  leaves are called healthy in 3% (PlantDoc) and 2% (Field-PV) of cases; most
  become Tomato Late Blight. Diseased images called healthy: 10.5% (PlantDoc),
  3.3% (Field-PV). In PlantVillage training, Tomato Late Blight is the only
  diseased tomato class with a large greenhouse series (GHLB, 668 of 1,308
  images; Tomato Healthy has one too, GH_HL, 408 of 1,106). A candidate
  explanation, untested.
- Artefacts: `results/v2/c0/` (`gap_table.csv`, `per_class.csv`,
  `scores.json` with confusion matrices, run records and per-image logits).

### C3-1: C3 (species head and channel orthogonal constraint on C2), 2026-12-28
- Definitions: DEC-016, `docs/research/c3-design.md` version 2. Code
  `7e5b2ab` (clean), 2 × T4, timm 1.0.30, the C2 recipe and learning rates,
  seeds 41 to 43, 20 epochs.
  - Kernel `pdd-train-v2` version 10: session about 23:27 on 27 December to
    08:48 on 28 December (9.35 hours), 10 runs. ResNet50 and ViT-Small seed
    43 were skipped by the 11-hour session budget.
  - Version 11 ran those two: session about 14:06 to 16:06 on 28 December
    (2.0 hours).
  - 12 runs complete, no resumes; training 102 to 109 minutes per run (C2:
    95 to 103). Checkpoint, output and species-output hashes were re-checked
    after download. Checkpoints are in private dataset `pdd-c3-checkpoints`.
  - Scored once, after all 12 existed, with the analysis fixed in DEC-016:
    DEC-014 exclusions, support 5, full space, 10,000 paired resamples, Holm
    across 8. Output hashes, run identifiers and seeds were checked.
  - Artefacts: `results/v2/c3/`.
- **Main comparison, macro-F1 C2 → C3** (seed means; change with 95% paired
  interval; Holm p). **No model changes significantly on either set.**

| Model | PlantDoc | Field-PV |
| --- | --- | --- |
| ConvNeXt-Tiny | 0.333 → 0.328, −0.005 [−0.020, +0.010], p = 1.00 | 0.516 → 0.546, +0.030 [−0.011, +0.068], p = 0.90 |
| Swin-Tiny | 0.321 → 0.322, +0.000 [−0.013, +0.013], p = 1.00 | 0.484 → 0.509, +0.025 [−0.001, +0.050], p = 0.49 |
| ViT-Small | 0.270 → 0.272, +0.002 [−0.009, +0.013], p = 1.00 | 0.493 → 0.493, −0.000 [−0.027, +0.025], p = 1.00 |
| ResNet50 | 0.301 → 0.313, +0.011 [−0.003, +0.026], p = 0.87 | 0.511 → 0.514, +0.003 [−0.029, +0.033], p = 1.00 |

  - Every interval includes zero. The largest point changes (Field-PV
    ConvNeXt-Tiny +0.030, Swin-Tiny +0.025) are about one C2 seed SD
    (0.029 and 0.007 to 0.015). On PlantDoc the changes are −0.005 to
    +0.011, against seed SDs of 0.004 to 0.017.
  - The intervals rule out a gain larger than about +0.03 on PlantDoc and
    +0.07 on Field-PV. C2 had added +0.06 to +0.14 and +0.17 to +0.23.
- Against C0, every change is significant (`compare_C3_vs_C0.json`, Holm
  across 8, all p < 0.0001): PlantDoc +0.065 to +0.142, Field-PV +0.215 to
  +0.246. These are about C2's gains over C0 (+0.063 to +0.131 and +0.186 to
  +0.243).
- PlantVillage test macro-F1, all 15 classes, per run: 0.981 to 0.992 (C2
  per run 0.982 to 0.991). On matched classes: PlantDoc 0.987 to 0.992, Field-PV
  0.983 to 0.989.
- **Gaps** (PlantVillage matched minus external, 95% interval): PlantDoc
  ConvNeXt-Tiny 0.664 [0.640, 0.687], ResNet50 0.676, Swin-Tiny 0.669,
  ViT-Small 0.715; Field-PV 0.443 [0.399, 0.498], 0.473, 0.477, 0.490.
- **Family comparison at C3** (gap, `statistics.json`, Holm across 6). The
  pattern is the same as at C2. On PlantDoc the transformers lose more than
  the CNNs (+0.022 [+0.008, +0.037], Holm p = 0.010), and ViT-Small loses
  more than ResNet50 (+0.039, Holm p = 0.002). Swin-Tiny against
  ConvNeXt-Tiny is not significant (+0.005, p = 0.80). On Field-PV no pair
  differs (Holm p ≥ 0.32).
- **Species head** (PlantVillage validation only, DEC-016): crop accuracy
  0.998 to 1.000 per run. Per-crop recall: pepper 1.000, potato 0.993 to
  0.996, tomato 0.999. The disease-derived crop accuracy on the same images
  is 0.999 to 1.000.
- **Training diagnostics** (seed means, epoch 1 → epoch 20).
  - Mean squared cosine: ConvNeXt-Tiny 0.130 → 0.137, Swin-Tiny 0.225 →
    0.140, ViT-Small 0.102 → 0.060, ResNet50 0.127 → 0.072.
  - The paper's largest |cosine| stays high: 0.96, 0.98, 0.90; ResNet50
    1.000 throughout.
  - Species loss falls to 0.008 to 0.012. Skipped scaler steps: 4 to 10 per
    run out of 8,920, in epoch 1 and then scattered through training, as
    expected from the scaler's periodic growth and back-off. Peak GPU memory
    1.4 to 2.6 GB.
  - Epoch-1 validation accuracy is lower than C2 for all four models (for
    example ConvNeXt-Tiny 0.826 against 0.886). By epoch 5 it is level
    (0.954 to 0.979 against 0.963 to 0.975). The final validation loss is
    within 0.005 of C2's.
- **Coarse tasks** (`coarse_tasks.json`; descriptive). Disease-derived crop
  accuracy is a little higher than at C2 for all eight model × set cases:
  PlantDoc 0.766 to 0.826 (C2 0.764 to 0.808), Field-PV 0.854 to 0.891 (C2
  0.843 to 0.876). No interval was computed. Specificity (healthy called
  healthy) is still low: PlantDoc 0.24 to 0.45, Field-PV 0.37 to 0.54, out of
  124 and 30 healthy images. Seed SD reaches 0.11, so the Field-PV rise for
  ConvNeXt-Tiny (0.34 → 0.54, about 6 of 30 images) is within noise.
- Tomato Late Blight's share of all external predictions: PlantDoc 35.9% →
  34.8%, Field-PV 27.8% → 29.6% (C2 → C3).
- **Against the paper's figure** (descriptive; accuracy on all 227 Field-PV
  images of our 15 classes, no DEC-014 exclusion, the paper's measure).
  - Ours, seed means: ResNet50 C1 0.417 → C3 0.587 (best seed 0.617);
    ConvNeXt-Tiny 0.454 → 0.626 (best seed 0.643); Swin-Tiny 0.604; ViT-Small
    0.593 at C3.
  - Gui et al., counted from their Table 3 (38-way ResNet50, one run):
    baseline 0.282 → full method 0.696.
  - Ours starts higher and ends lower. Their figure involved settings
    chosen on Field-PV and a different training recipe (paper note, points
    1 and 5), so the comparison is a reference, not a test.
- **Reading.** C3 minus C2 identifies the joint effect of the two additions
  as defined in DEC-016. It is not distinguishable from zero for any model.
  Separating the two parts is task 5.14 (DEC-016: run whatever C3 shows).
  The smoke run's measurement that the orthogonal term's gradient is about
  1 to 3% of the disease term's is consistent with a small effect. It does
  not establish one, and no α was changed.

### C2-1: C2 (background replacement and leaf resizing), 2026-12-11
- Kernel `pdd-train-v2` version 6, code `96ce187` (clean), 2 × T4, same
  environment as C0-1; masks `pdd-leaf-masks-v1`, 123 training backgrounds
  from `pdd-backgrounds-v1`. Session 21:56 on 10 December to about 08:08 on
  11 December (36,708 s = 10.2 hours) for 19.7 hours of training (95 to 103
  minutes per run, against about 30 at C0; CPU-bound). 12 runs complete.
  Version 5 failed at set-up first (wrong PlantVillage root; no training).
  Artefacts: `results/v2/c2/`.
- Macro-F1 (seed means; DEC-014, support 5, full space), C1 → C2, change with
  95% paired bootstrap interval (10,000 resamples; Holm across 8 tests, all
  p < 0.001):

| Model | PlantDoc | Field-PV |
| --- | --- | --- |
| ConvNeXt-Tiny | 0.261 → 0.333, +0.072 [+0.051, +0.093] | 0.351 → 0.516, +0.165 [+0.124, +0.205] |
| Swin-Tiny | 0.217 → 0.321, +0.104 [+0.081, +0.127] | 0.307 → 0.484, +0.177 [+0.131, +0.224] |
| ViT-Small | 0.212 → 0.270, +0.057 [+0.037, +0.077] | 0.300 → 0.493, +0.194 [+0.148, +0.240] |
| ResNet50 | 0.162 → 0.301, +0.139 [+0.116, +0.162] | 0.284 → 0.511, +0.227 [+0.180, +0.276] |

- Against C0, every change is also significant: PlantDoc +0.063 to +0.131,
  Field-PV +0.186 to +0.243 (`compare_C2_vs_C0.json`). PlantVillage test
  macro-F1 0.988–0.991 (C1: 0.978–0.990).
- Family comparison at C2 (gap, `statistics.json`, Holm across 6): on PlantDoc
  the transformers lose more than the CNNs (+0.022 [+0.007, +0.036], Holm
  p = 0.020) and ViT-Small loses more than ResNet50 (+0.029, Holm p = 0.039),
  the reverse of C0; Swin-Tiny against ConvNeXt-Tiny is not significant. On
  Field-PV no pair differs.
- Coarse tasks (`coarse_tasks.json`): crop accuracy 0.76–0.81 on PlantDoc and
  0.84–0.88 on Field-PV; healthy-versus-diseased balanced accuracy 0.62–0.72,
  because healthy leaves are still mostly called diseased (specificity
  0.25–0.44).
- Tomato Late Blight's share of all external predictions: PlantDoc 35% (C0)
  → 36% (C2); Field-PV 52% → 27%.
### C1-1: C1 (basic augmentation), 2026-12-10

- Kernel `pdd-train-v2` version 4, code `b19f23e` (clean), 2 × T4, same
  environment as C0-1; queued from 12:09 to about 13:00, session 5.1 hours for
  9.8 hours of training (the C1 augmentation is CPU-bound). 12 runs complete,
  checkpoint hashes verified. Artefacts: `results/v2/c1/`.
- Macro-F1 (seed means; DEC-014, support 5, full space), C0 → C1, change with
  95% paired bootstrap interval (10,000 resamples; Holm across 8 tests):

| Model | PlantDoc | Field-PV |
| --- | --- | --- |
| ConvNeXt-Tiny | 0.237 → 0.261, +0.023 [+0.007, +0.040], p = 0.043 | 0.330 → 0.351, +0.021 [−0.015, +0.056], p = 1.00 |
| Swin-Tiny | 0.207 → 0.217, +0.010 [−0.006, +0.026], p = 1.00 | 0.294 → 0.307, +0.013 [−0.021, +0.049], p = 1.00 |
| ViT-Small | 0.207 → 0.212, +0.005 [−0.010, +0.020], p = 1.00 | 0.263 → 0.300, +0.036 [+0.007, +0.064], p = 0.11 |
| ResNet50 | 0.171 → 0.162, −0.009 [−0.024, +0.007], p = 1.00 | 0.268 → 0.284, +0.016 [−0.022, +0.057], p = 1.00 |

- PlantVillage test macro-F1 falls slightly (0.990–0.995 → 0.978–0.990).
  Only ConvNeXt-Tiny on PlantDoc improves significantly after correction.
- PlantDoc, C0 → C1: ResNet50 is the only model whose score falls (−0.009),
  and ViT-Small barely moves (+0.005). Both changes are inside their 95%
  intervals and smaller than the C0 seed spread (SD 0.021 and 0.016), so
  neither is distinguishable from no change. The per-class files show that
  Tomato Yellow Leaf Curl Virus drops for both (F1, mean of 3 seeds: ResNet50
  0.17 → 0.03, ViT-Small 0.14 → 0.07; recall 0.10 → 0.01 and 0.08 → 0.04), and
  for ResNet50 also Leaf Mould (0.07 → 0.00) and Septoria (0.27 → 0.22).
  Explanation **proposed, not tested**: the C1 colour jitter (hue ±0.2,
  saturation ±40%) and random greyscale teach the models to ignore leaf
  colour, and yellowing is the main visible sign of Yellow Leaf Curl Virus
  (and the yellow patches of Leaf Mould), so a cue those classes depend on is
  weakened. The gains on other classes roughly cancel the losses.
- `results/v2/c1/compare_C1_vs_C0.json`, `gap_table.csv`, `coarse_tasks.json`.

### R-C3: simulated real-world conditions on the C3 models, 2026-12-28
- Kernel `pdd-robustness` version 6, code `92e2efe` (as R-C0 to R-AB),
  checkpoints from `pdd-c3-checkpoints` (12 runs, hashes checked); the same
  584-image sample and 60 corrupted settings. Pushed 16:47; session about
  18:27 to 18:46 (19 minutes, 1,111 s logged).
- Mean macro-F1 over all corrupted settings, C2 → C3 (seed SD at C3):
  ResNet50 0.776 → 0.774 (0.005); ConvNeXt-Tiny 0.841 → 0.848 (0.002);
  ViT-Small 0.840 → 0.832 (0.009); Swin-Tiny 0.822 → 0.824 (0.005). Clean
  0.984 to 0.991, unchanged.
- Three of the four changes are within one seed SD. ConvNeXt-Tiny's +0.006
  is about three times its small seed SD. It comes from camera quality
  (0.657 → 0.675; out-of-focus blur 0.47 → 0.52, low resolution 0.54 →
  0.58). ViT-Small's −0.009 is also mostly camera quality (0.670 → 0.651).
  No interval is computed for robustness, so these are descriptive. The
  reading is that C3 leaves robustness to simulated conditions about where
  C2 left it.
- Inference speed at batch 1 (ms per image): ResNet50 10.6, ConvNeXt-Tiny
  21.2, Swin-Tiny 14.5, ViT-Small 8.7. The C3 checkpoints are the plain
  models, so the speed is the same as before.
- Artefacts: `results/v2/robustness/c3/`.

### R-AB: simulated real-world conditions on the ablation models, 2026-12-12
- Kernel `pdd-robustness` version 4 (A-BR and A-LR, checkpoints from
  `pdd-ablation-checkpoints`); same sample and corruptions as R-C0. Session 17
  minutes.
- Mean macro-F1 over all corrupted settings, C1 / A-BR / A-LR / C2: ResNet50
  0.723 / 0.720 / 0.774 / 0.776; ViT-Small 0.782 / 0.776 / 0.835 / 0.840.
- The recovery of blur, low resolution and zoom-out at C2 comes from leaf
  resizing: A-LR matches C2 (ResNet50 defocus 0.32 / 0.34 / 0.48 / 0.47, low
  resolution 0.41 / 0.39 / 0.58 / 0.55, zoom-out 0.66 / 0.64 / 0.98 / 0.97;
  ViT-Small the same pattern), while A-BR stays at the C1 level. This was the
  prediction recorded under R-C2 before this run. It supports, but does not
  prove, the proposed mechanism (rescaling softens training images); greater
  scale variety alone would give the same pattern.
- A-BR against C1 is unchanged within seed noise (ResNet50 0.723 → 0.720,
  seed SD 0.006 to 0.012; ViT-Small 0.782 → 0.776, SD 0.007 to 0.010). Expected:
  the corruptions keep the PlantVillage background and alter lighting, camera
  quality and framing, none of which background replacement simulates.
  Proposed, untested reason for the slight dip: A-BR trains 30% of images on
  other backgrounds, and its clean PlantVillage score is also slightly lower
  (ResNet50 0.978 → 0.973, ViT-Small 0.988 → 0.979); the corrupted average
  follows the clean score.
- Only ResNet50 and ViT-Small were in this first run. The four-model run
  below adds ConvNeXt-Tiny and Swin-Tiny.
- Artefacts: `results/v2/robustness/ablation/`.
- **Extended to four models (27 December).** Kernel `pdd-robustness` version
  5, the same code (`92e2efe`), all 24 ablation checkpoints from
  `pdd-ablation-checkpoints` version 2, the same sample and corruptions.
  Queued 20:02 to about 21:19, session about 21:19 to 21:50 (31 minutes).
  ResNet50 and ViT-Small reproduce version 4 exactly (mean corrupted
  macro-F1 equal to 4 decimals). Mean macro-F1 over all corrupted settings,
  C1 / A-BR / A-LR / C2:

| Model | C1 | A-BR | A-LR | C2 |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.797 | 0.793 | 0.850 | 0.841 |
| Swin-Tiny | 0.786 | 0.775 | 0.832 | 0.822 |
| ViT-Small | 0.782 | 0.776 | 0.835 | 0.840 |
| ResNet50 | 0.723 | 0.720 | 0.774 | 0.776 |

  - The two-model pattern holds for all four. Leaf resizing alone gives all
    of C2's recovery on framing and camera quality (ConvNeXt-Tiny zoom-out
    0.81 / 0.78 / 0.98 / 0.97, out-of-focus blur 0.36 / 0.38 / 0.49 / 0.47,
    low resolution 0.40 / 0.42 / 0.57 / 0.54; Swin-Tiny the same pattern).
    A-BR stays at the C1 level (seed SD of the mean 0.004 to 0.015).
  - For ConvNeXt-Tiny and Swin-Tiny, A-LR is slightly above C2 (+0.009,
    +0.010). That is about one seed SD, so it reads as "level".
  - Descriptive, not tested: colour cast is the one setting where the two
    parts pull apart. A-BR is at or above C1 for every model (for example
    ConvNeXt-Tiny 0.91 → 0.94); A-LR is below C1 for every model (0.90, 0.86,
    0.84, 0.85 against 0.91, 0.91, 0.88, 0.89). C2 is at or above C1.
  - Artefacts: `results/v2/robustness/ablation/four_models/`.
### AB-1: component ablation (A-BR, A-LR), 2026-12-12; extended to four models 2026-12-27
- A-BR = C1 + background replacement only; A-LR = C1 + leaf resizing only;
  seeds 41 to 43, 20 epochs, learning rates from LR-1, code `96ce187` for all
  24 runs, 2 × T4.
  - Kernel `pdd-train-v2` version 7: ResNet50 (3e-4) and ViT-Small (3e-5).
    Session 17:41 on 11 December to 01:54 on 12 December (29,263 s = 8.1
    hours; crossed the weekly quota reset) for 15.1 hours of training.
  - Version 8 (DEC-011 amendment, decided after the two-model results):
    ConvNeXt-Tiny and Swin-Tiny (1e-4). Session about 15:45 to 23:56 on
    15 December (29,422 s = 8.2 hours) for 15.4 hours of training.
  - 24 runs complete, no resumes; checkpoint and output hashes re-checked
    after download. All 24 checkpoints are in private dataset
    `pdd-ablation-checkpoints` (version 2).
  - Artefacts: `results/v2/ablation/` (`runs/` holds all 24 records). The
    first, two-model scoring stays in `A-BR/`, `A-LR/` and `compare_*.json`.
    The four-model scoring is in `four_models/`, made with the hardened
    scoring code (`958a580`): output hashes, run identifiers and seeds
    checked, Holm across the 8 tests of each comparison file.
- Macro-F1 (seed means; DEC-014, support 5, full space), four models:

| Model, set | C1 | A-BR | A-LR | C2 |
| --- | --- | --- | --- | --- |
| ConvNeXt-Tiny, PlantDoc | 0.261 | 0.305 | 0.269 | 0.333 |
| Swin-Tiny, PlantDoc | 0.217 | 0.272 | 0.227 | 0.321 |
| ViT-Small, PlantDoc | 0.212 | 0.247 | 0.226 | 0.270 |
| ResNet50, PlantDoc | 0.162 | 0.243 | 0.213 | 0.301 |
| ConvNeXt-Tiny, Field-PV | 0.351 | 0.378 | 0.505 | 0.516 |
| Swin-Tiny, Field-PV | 0.307 | 0.398 | 0.439 | 0.484 |
| ViT-Small, Field-PV | 0.300 | 0.397 | 0.388 | 0.493 |
| ResNet50, Field-PV | 0.284 | 0.325 | 0.457 | 0.511 |

- Four models, paired changes (10,000 resamples; Holm across 8 per file;
  "p < 0.0001" means no resample crossed zero):
  - **Against C1.** A-BR helps on PlantDoc for all four (+0.034 to +0.081,
    all p < 0.0001). On Field-PV it helps Swin-Tiny (+0.091) and ViT-Small
    (+0.098, both p < 0.0001) and ResNet50 (+0.041, Holm p = 0.047), but not
    clearly ConvNeXt-Tiny (+0.028 [−0.003, +0.060], Holm p = 0.079). A-LR
    helps on Field-PV for all four (+0.089 to +0.173, all p < 0.0001). On
    PlantDoc it helps only ResNet50 (+0.051, p < 0.0001); ConvNeXt-Tiny
    +0.009, Swin-Tiny +0.010 and ViT-Small +0.014 are not significant (Holm
    p = 0.19 to 0.36).
  - **C2 against each part alone.** C2 beats A-BR in all 8 cases (+0.023 to
    +0.186, Holm p ≤ 0.002). It beats A-LR in 6 of 8. The exceptions are on
    Field-PV: ConvNeXt-Tiny (+0.011 [−0.032, +0.054], Holm p = 0.62) and
    Swin-Tiny (+0.045, Holm p = 0.064). For ConvNeXt-Tiny on Field-PV, leaf
    resizing alone reaches the C2 score (0.505 against 0.516).
  - **A-LR against A-BR.** On PlantDoc, background replacement is ahead for
    all four (−0.020 to −0.045). This is significant for ConvNeXt-Tiny,
    ResNet50 and Swin-Tiny (Holm p ≤ 0.021) but not for ViT-Small (Holm
    p = 0.11). On Field-PV, leaf resizing is far ahead for both CNNs
    (ConvNeXt-Tiny +0.127, ResNet50 +0.132, p < 0.0001). For both transformers
    the two are level (Swin-Tiny +0.041, Holm p = 0.12; ViT-Small −0.009,
    p = 0.71).
  - **Descriptive, not tested (found after the results):** on Field-PV, leaf
    resizing alone gave the CNNs more (+0.155, +0.173) than the transformers
    (+0.132, +0.089). Background replacement alone gave the transformers more
    (+0.091, +0.098) than the CNNs (+0.028, +0.041). The pattern holds for
    both models of each family. No family-level test was pre-declared, so
    this is a pattern to report as exploratory, not a finding.
  - **Additivity** (sum of the two single gains over C1 against the C2 gain;
    no intervals). ResNet50 PlantDoc 0.132 / 0.139, Field-PV 0.214 / 0.227;
    ViT-Small 0.048 / 0.057 and 0.187 / 0.194. ConvNeXt-Tiny 0.053 / 0.072
    and 0.183 / 0.165; Swin-Tiny 0.065 / 0.104 and 0.223 / 0.177. For the
    second pair the combination gives more than the sum on PlantDoc and less
    on Field-PV, so "the gains add up" holds only roughly.
- PlantVillage test macro-F1 (all 15 classes, per run): A-BR 0.972–0.983,
  A-LR 0.987–0.992. *Correction:* the earlier two-model entry gave
  "A-BR 0.976–0.986", which is the score on the classes matched to each
  external set, not on all 15 classes.

Two-model analysis as first recorded (12 December; ResNet50 and ViT-Small;
`compare_*.json` at the top of `results/v2/ablation/`):

- Paired changes, 95% bootstrap intervals (10,000 resamples; Holm across the
  4 tests of each comparison file, not across files):
  - Against C1, every change is positive and significant except ViT-Small
    A-LR on PlantDoc (+0.014 [−0.001, +0.029], p = 0.065).
  - C2 beats each component alone in all 8 cases (+0.023 to +0.186, all
    p ≤ 0.004): both components contribute.
  - A-LR against A-BR: on PlantDoc background replacement is ahead (ResNet50
    −0.030, p = 0.016; ViT-Small −0.020, p = 0.073); on Field-PV leaf resizing
    is far ahead for ResNet50 (+0.132, p < 0.001) and level for ViT-Small
    (−0.009, p = 0.71).
  - The two single-component gains add up roughly to the C2 gain (sum of
    gains over C1 against C2 gain: ResNet50 PlantDoc 0.132 / 0.139, Field-PV
    0.214 / 0.227; ViT-Small 0.048 / 0.057 and 0.187 / 0.194).
- PlantVillage test macro-F1: A-BR 0.976–0.986, A-LR 0.989–0.991.
### S-BG2: similar-colour stress test of the C3 models, 2026-12-28
- Kernel `pdd-stress-backgrounds` version 2, code `de8b2e6` (as S-BG1),
  checkpoints from `pdd-c2-checkpoints` and `pdd-c3-checkpoints` (24 runs,
  hashes checked). Pushed 18:49; session about 20:00 to 20:36 (2,174 s).
- **Reproduction.** C2 was run again. All 40 summary values (accuracy and
  macro-F1, 4 models × 5 groups) equal S-BG1's exactly, and the composite
  list (`stress_composites.csv`) is byte-identical. So the C2 and C3
  numbers below come from the same 5,810 composites.
- Accuracy, seed means, C2 → C3 (original background; all composites;
  similar / medium / distinct):

| Model | Original | All composites | Similar | Medium | Distinct |
| --- | --- | --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.984 → 0.983 | 0.973 → 0.968 | 0.975 → 0.969 | 0.972 → 0.966 | 0.977 → 0.977 |
| Swin-Tiny | 0.987 → 0.986 | 0.976 → 0.976 | 0.973 → 0.975 | 0.974 → 0.974 | 0.987 → 0.984 |
| ViT-Small | 0.985 → 0.984 | 0.962 → 0.961 | 0.961 → 0.956 | 0.960 → 0.959 | 0.973 → 0.973 |
| ResNet50 | 0.989 → 0.990 | 0.975 → 0.974 | 0.974 → 0.976 | 0.975 → 0.973 | 0.979 → 0.973 |

- Every change is 0.006 or less. Seed SD on all composites is 0.002 to
  0.004 at C3. ConvNeXt-Tiny's −0.005 is about twice its SD, but small.
  C3 keeps C2's robustness to unseen backgrounds, with no colour-group
  effect. The caveat of S-BG1 still applies: C2 and C3 trained with the
  same compositing method, so this shows transfer to new backgrounds, not
  to real photographs.
- Artefacts: `results/v2/stress/c3/` (the composite list is the same as
  in `results/v2/stress/` and is not duplicated).

### S-BG1: similar-colour background stress test, 2026-12-11
- Kernel `pdd-stress-backgrounds` version 1, code `de8b2e6`; checkpoints from
  `pdd-c{0,1,2}-checkpoints` (36 runs, hashes checked); rules in
  `docs/research/c2-design.md` section 5. 581 test images (3 without a passed
  mask left out) × 10 of the 55 held-out stress backgrounds = 5,810
  composites. Session 52 minutes.
- Accuracy, seed means (original background → all composites; similar /
  medium / distinct colour groups):

| Model | C0 | C1 | C2 |
| --- | --- | --- | --- |
| ConvNeXt-Tiny | 0.994 → 0.718; 0.643 / 0.723 / 0.799 | 0.978 → 0.724; 0.671 / 0.728 / 0.779 | 0.984 → 0.973; 0.975 / 0.972 / 0.977 |
| Swin-Tiny | 0.995 → 0.689; 0.623 / 0.691 / 0.776 | 0.990 → 0.692; 0.604 / 0.706 / 0.757 | 0.987 → 0.976; 0.973 / 0.974 / 0.987 |
| ViT-Small | 0.994 → 0.648; 0.561 / 0.655 / 0.741 | 0.988 → 0.684; 0.622 / 0.689 / 0.748 | 0.985 → 0.962; 0.961 / 0.960 / 0.973 |
| ResNet50 | 0.991 → 0.645; 0.568 / 0.656 / 0.708 | 0.978 → 0.507; 0.430 / 0.524 / 0.539 | 0.989 → 0.975; 0.974 / 0.975 / 0.979 |

- C0 and C1 lose 25 to 47 points on unseen backgrounds, most on similar
  colours (accuracy rises by 0.14 to 0.18 from similar to distinct at C0).
  Mostly green backgrounds (green share > 0.5, 740 composites): mean C0
  accuracy 0.54 against 0.70 on the rest. C2 loses 1 to 2 points and shows no
  colour-group effect. ResNet50 at C1 is worse than at C0 (0.645 → 0.507).
- **Caveats.** C2 was trained with the same compositing procedure on other
  backgrounds, so for C2 only the backgrounds are new; the test measures
  transfer to unseen backgrounds, not to real photographs. Groups differ in
  class mix (similar: most often Tomato Healthy and Target Spot; distinct:
  Yellow Leaf Curl Virus, 204 of 875), so group differences mix colour and
  class effects.
- Artefacts: `results/v2/stress/`.
### R-C2: simulated real-world conditions on the C2 models, 2026-12-11
- Kernel `pdd-robustness` version 3, code `740cb4a`; C2 checkpoints read from
  the training kernel's version 6 output; same sample and corruptions as R-C0.
  Session 18 minutes.
- Mean macro-F1 over all corrupted settings, C0 → C1 → C2: ConvNeXt-Tiny
  0.809 → 0.797 → 0.841; ViT-Small 0.791 → 0.782 → 0.840; Swin-Tiny 0.758 →
  0.786 → 0.822; ResNet50 0.633 → 0.723 → 0.776. Seed SD at C2 0.002 to 0.015.
- Zoom-out rises to 0.96–0.97 for every model (C1 0.66–0.81), as expected from
  leaf resizing. Out-of-focus blur and low resolution recover to about the C0
  level or above (for example ResNet50 defocus 0.32 → 0.47, low resolution
  0.41 → 0.55). Explanation **proposed, not tested**: the rescaling inside leaf
  resizing softens training images; the A-LR and A-BR ablation can test it.
  Sensor noise, JPEG and motion blur roughly unchanged from C1. Camera quality
  (group mean 0.50–0.67) is now the weakest group; lighting 0.96–0.97, framing
  0.96–0.98.
- Artefacts: `results/v2/robustness/c2/`.
### R-C1: simulated real-world conditions on the C1 models, 2026-12-10

- Kernel `pdd-robustness` version 2, code `a18de6a`; C1 checkpoints read from
  the training kernel's version 4 output; same sample and corruptions as R-C0.
- Mean macro-F1 over all corrupted settings, C0 → C1: ConvNeXt-Tiny 0.809 →
  0.797; ViT-Small 0.791 → 0.782; Swin-Tiny 0.758 → 0.786; ResNet50 0.633 →
  0.723.
- Lighting robustness rises for every model (group mean 0.76–0.95 → 0.95–0.97;
  ResNet50 darker 0.71 → 0.98, low contrast 0.60 → 0.96), as expected from the
  colour jitter. Out-of-focus blur and low resolution get worse for every
  model (for example ConvNeXt-Tiny 0.51 → 0.36 and 0.57 → 0.40). Sensor noise
  improves (ResNet50 0.18 → 0.33).
- The small falls in the overall average for ConvNeXt-Tiny (−0.012) and
  ViT-Small (−0.009) are smaller than their C0 seed spread (SD 0.015 and
  0.013), so they read as no change. They are the net of the lighting gain and
  the blur and low-resolution loss; models that were already good with
  lighting at C0 had little to gain. ResNet50, poor with lighting at C0
  (0.76), gains most. Explanation of the blur loss **proposed, not tested**:
  C1 never shows a blurred image, and its colour and rotation changes may push
  the models to rely more on fine detail (lesion edges, texture), which blur
  and low resolution remove.
- Artefacts: `results/v2/robustness/c1/`.

### R-C0: simulated real-world conditions on the C0 models, 2026-12-10

- Kernel `williamkyaww/pdd-robustness` version 1, code `5c66ffd`, Tesla T4,
  same image as the training runs; checkpoints from dataset
  `williamkyaww/pdd-c0-checkpoints`, each checked against its run record.
- Sample: PlantVillage v2 test, up to 40 images per class with seed 0 (584
  images; Potato Healthy has 24). 12 corruptions × 5 severities
  (`src/corruptions.py`), fixed before scoring.
- Macro-F1, mean over 3 seeds: clean → mean over all 60 corrupted settings
  (relative drop): ConvNeXt-Tiny 0.994 → 0.809 (19%); ViT-Small 0.994 →
  0.791 (20%); Swin-Tiny 0.995 → 0.758 (24%); ResNet50 0.991 → 0.633 (36%).
- By group (mean macro-F1): lighting 0.76 to 0.95, camera quality 0.44 to
  0.65, framing 0.79 to 0.89. Most damaging: out-of-focus blur, low
  resolution, sensor noise (ResNet50 falls to 0.46 at the mildest noise level).
  Least damaging: shadow and leaf cut off.
- Inference on a T4 with mixed precision, batch 1: ViT-Small 7.9 ms, ResNet50
  10.6 ms, Swin-Tiny 14.8 ms, ConvNeXt-Tiny 19.7 ms per image; batch 64: 1,047,
  770, 449 and 629 images per second.
- Artefacts: `results/v2/robustness/c0/` (`robustness_C0.json`, per-image
  logits, `robustness_curves_C0.png`).

### S-C3: C3 smoke run, 2026-12-27 (a code check, not a result)

- Kernel `pdd-train-v2` version 9, code `7e5b2ab` (clean), 2 × T4, timm
  1.0.30. Pushed 21:54, queued until about 22:29, session about 22:29 to
  23:13 (2,653 s = 0.74 hours; about 22 minutes of it is set-up and dataset
  checks). Four runs `smoke-C3-<model>-s41`: the full training set (14,250
  images), 2 epochs, PlantVillage validation only. No external set was
  staged or scored: the log reads "external test sets staged: False", and
  the records list only the training and validation manifests.
- **Checks passed.** All four runs completed (exit 0). The training path
  matched the plain model exactly on timm 1.0.30 (forward check 0.0). There
  were no non-finite losses. The gradient scaler skipped 2 to 10 steps in
  epoch 1 (calibration) and none in epoch 2. Each final checkpoint matched
  its hash and loaded strictly into the plain timm model on the laptop. On
  32 validation images, CPU float32 logits were within 0.016 of the saved
  GPU logits, with identical predictions.
- **Time and memory.** Seconds per epoch, C3 smoke against C2 seed 41
  (epochs 1–2): ConvNeXt-Tiny 324, 316 against 315, 307; ResNet50 295, 296
  against 277, 285; Swin-Tiny 305, 307 against 298, 300; ViT-Small 299, 300
  against 286, 277. That is 2 to 6% slower than C2. The projected C3
  session is about 10.6 hours. Peak GPU memory 1.4 to 3.3 GB of 15 GB.
- **Loss terms** (epoch means; the orthogonal term unweighted). Epoch 1 →
  epoch 2: species 0.40–3.97 → 0.06–0.12. Orthogonal (mean squared cosine):
  ConvNeXt-Tiny 0.126 → 0.204, Swin-Tiny 0.224 → 0.272, ViT-Small 0.105 →
  0.136, ResNet50 0.123 → 0.109.
- **Paper's largest |cosine|** (logged, not trained): ConvNeXt-Tiny 0.94 →
  0.98, Swin-Tiny 0.98 → 0.98, ViT-Small 0.92 → 0.95, ResNet50 1.000 in both
  epochs. For ResNet50 some pair of channels is an exact duplicate in every
  image, where the paper's form has no gradient. Valid channels per image:
  ResNet50 about 1,370 to 1,410 of 2,048 (the rest are all zero after ReLU);
  all channels for the other three; no degenerate image.
- **Gradient norms on the shared backbone** (fixed batch of 8, weighted
  terms; start → end of the 2 epochs). Disease 3.2–11.0 → 3.4–10.6; species
  2.1–82 → 0.6–7.3; orthogonal 0.036–0.12 → 0.026–0.12. Every term reaches
  the backbone. The orthogonal term's push is about 1 to 3% of the disease
  term's. This is recorded, not acted on: α = 0.1 is fixed (DEC-016).
- **Species head on PlantVillage validation** after 2 epochs: crop accuracy
  0.984–0.995 (disease-derived 0.995–0.998).
- **Observation, not a result.** In epoch 1 the species term pulls hard for
  ConvNeXt-Tiny: its first-batch species loss was 23.2, because its raw
  stage-3 features are large and the new head starts with large logits.
  Epoch-1 validation accuracy against C2 at the same seed: ConvNeXt-Tiny
  0.820 against 0.919, Swin-Tiny 0.838 against 0.908, ViT-Small 0.807
  against 0.873, ResNet50 0.907 against 0.887. Epoch 2 is not comparable
  (the 2-epoch schedule decays faster). Whether this washes out over 20
  epochs is for the C3 runs to show.
- Artefacts: `results/v2/smoke/2026-12-27-c3-kaggle-v9/` (records only).

### LR-1: learning-rate check, 2026-12-09 (tuning, not a result)

- Kernel `williamkyaww/pdd-train-v2` version 2, code `89dea31` (clean), Tesla
  T4 x2 with one run per GPU; PyTorch 2.11.0, timm 1.0.30; session 128 minutes.
- 15 runs: five models × {3e-5, 1e-4, 3e-4}, seed 41, C0, 10 epochs,
  PlantVillage validation only. All complete; none diverged.
- Chosen by lowest final validation loss: ResNet50 3e-4, ConvNeXt-Tiny 1e-4,
  ViT-Small 3e-5, Swin-Tiny 1e-4, EfficientNet-B0 3e-4 (table in protocol
  section 6).
- Artefacts: `results/v2/lrcheck/` (records, validation logits, `summary.csv`,
  `choice.json`); report by `src/lr_check_report.py`.

### S-K1: Kaggle smoke run, 2026-12-09

- Kernel `williamkyaww/pdd-train-v2` version 1, code `2dc8baf` fetched as a GitHub archive (clean tree recorded); 2 x Tesla T4 (one used), CUDA 13.0, PyTorch 2.11.0, torchvision 0.26.0, timm 1.0.30, Python 3.13.16; about 3.5 minutes in total.
- On the platform: PlantVillage 20,638 of 20,638 images, PlantDoc 1,023 of 1,023 and Field-PV 227 of 227 matched their manifest SHA-256.
- All five pretrained weight sets loaded; file sizes and SHA-256 recorded.
- `smoke-C0-resnet50-s41`: 1 epoch on 8 images per class with AMP; complete record, checkpoint (hash re-checked after download) and per-image logits for all four evaluation sets. Its scores carry no meaning.
- Artefacts: `results/v2/smoke/2026-12-09-kaggle-v1/` (records only; the checkpoint stays outside the repository).
- Not shown on the GPU: resumption after an interruption (shown on CPU by `tests/test_train_v2.py`).

### H-P2: what the records show

All 12 run records share the same split hashes, hyperparameters, GPU and PyTorch
version, and the leaderboard recomputes exactly from the per-run metrics.

| Model | Mean test accuracy | Mean macro-F1 | Test errors per seed (of 3,096) |
| --- | --- | --- | --- |
| ResNet18 | 0.99817 | 0.99845 | 8, 4, 5 |
| EfficientNet-B0 | 0.99795 | 0.99824 | 5, 9, 5 |
| ViT-Small/16 | 0.99731 | 0.99757 | 11, 7, 7 |
| ResNet50 | 0.99623 | 0.99614 | 8, 14, 13 |

Protocol: full fine-tuning, AdamW, learning rate 3e-4 (CNNs) and 1e-4 (ViT),
weight decay 1e-4, cosine schedule over 30 epochs, early stopping with patience
7 on validation accuracy, batch 32, mixed precision, inverse-frequency weighted
cross-entropy, best checkpoint by validation accuracy. Runs took 23 to 37
minutes each, 6.0 T4-hours in total.

### H-P2: limits on what it can support

1. **Same-leaf leakage.** 2,444 of the 3,096 v1 test images (79%) show a leaf
   that is also photographed in the v1 training set; 3,106 of 5,140 identified
   leaves are divided between partitions. The scores are therefore optimistic
   in-distribution figures.
2. **No checkpoints.** The four `models/phase2/*/seed_41/best.pth` files are
   older files (2 March 2026) whose size and hash differ from the logged runs
   (14 March); seeds 42 and 43 are absent; the export archive holds no weights.
   The two Drive folders named by the owner hold only `Datasets.zip`, `CSV.zip`
   and the seed-44 candidate archive (checked 2026-11-11).
3. **No per-image predictions.** Only confusion matrices and class reports were
   saved, so paired tests and error galleries cannot be produced.
4. **Unequal pretraining.** ViT-Small used ImageNet-21k weights
   (`augreg_in21k_ft_in1k`); the CNNs used ImageNet-1k weights. Weight
   identifiers were resolved from the pinned library defaults; run logs record
   neither library versions nor weight names.
5. **Ceiling.** Models differ by a handful of images; the ranking is
   descriptive only.

## Data facts

| Fact | Evidence |
| --- | --- |
| Local PlantVillage subset: 20,638 images, 15 classes, all 256×256 | `CSV/plantvillage_multiclass_labels.csv`; audit 2026-11-11 |
| Three sampled local files are byte-identical to upstream `raw/color`; upstream `raw/segmented` counterparts exist | spMohanty/PlantVillage-Dataset, checked 2026-11-11 |
| Split v1: 14,446 / 3,096 / 3,096, image-level random, seed 42; hashes match its manifest | `results/split_manifests/latest_split_manifest.json`; `tests/test_split_v2_frozen.py::test_v1_split_is_untouched` |
| 14 same-class byte-identical image pairs; 20 pairs within 2 bits of dHash | `manifests/plantvillage/image_index.csv` |
| Two healthy-leaf photographs (`GH_HL Leaf 170`, `GH_HL Leaf 173.2`) are filed under Tomato Late Blight | Visual check 2026-11-11; `manifests/plantvillage/splits/v2/excluded.csv` |
| Each class comes from one to three capture series (for example all 1,000 Potato Early Blight images are one series) | File-name analysis 2026-11-11 |
| Split v2: 14,250 / 3,101 / 3,111 (20,462 images; 176 excluded); no leaf, duplicate or near-duplicate crosses a partition; unmapped series separated by more than 20 captures | `manifests/plantvillage/splits/v2/manifest.json` and `report.json`; `tests/test_split_v2_frozen.py` |
| Split v2 test partition: 779 identified leaves plus 384 images from series without leaf identifiers | `manifests/plantvillage/image_index.csv` |
| Field-PV, our 15 classes (FPDR commit `58e393c`): 227 images, all decodable, all included; 8 to 37 per class | `manifests/external/field_pv/v1/`; `tests/test_external_frozen.py` |
| PlantDoc, our 13 listed classes (commit `5467f60`): 1,100 images; 1,023 included after 56 conflicting-label copies and 21 same-label copies were excluded; whole images, not leaf crops | `manifests/external/plantdoc/v1/`; seeded visual sample of 24 |
| No PlantDoc or Field-PV image matches a PlantVillage image (SHA-256, or dHash within 2 bits) | Both manifests; `tests/test_external_frozen.py` recomputes it |
| 23 photographs appear in both PlantDoc and Field-PV; 6 carry different labels in the two sets | `also_in` column of the PlantDoc manifest; all 23 checked by eye |
| All 41 PlantDoc duplicate groups found only by dHash are the same photograph | Visual check, 2026-11-12 |

The images of both external sets were streamed from their pinned commits into
memory to build the manifests; none is stored on the laptop or in the
repository. Verified facts and open questions are in `docs/research/datasets.md`.

## Verified capabilities

| Capability | Where | Verification |
| --- | --- | --- |
| Frozen-split guard (hash check tolerant of line endings) | `src/split_guard.py` | Used by the tests on both v1 and v2 manifests |
| Leaf grouping and leaf-grouped split builder (refuses to overwrite) | `src/leaf_groups.py`, `src/build_split_v2.py` | 20 unit tests in `tests/test_leaf_groups.py`; 11 checks on the frozen files in `tests/test_split_v2_frozen.py` |
| Dataset loader, transforms, v1 training loop and benchmark runner | `src/datasets.py`, `src/transforms.py`, `src/training.py`, `src/run_phase2_benchmark.py` | Executed for H-P2 in March 2026; not re-run since; 2 loader tests |
| Cross-class duplicate screening | `src/integrity.py` | 2 unit tests |
| Historical analysis plots | `src/phase2_analysis.py` | Outputs present under `results/phase2/analysis/` |
| Checkpoint-hash guard for error analysis | `src/phase2_error_analysis.py` | Correctly refuses the stale local checkpoints |

| Documentation checks: relative links resolve and named repository paths exist (current documents only) | `tests/test_docs_links.py` | 2 tests |
| v1 scripts refuse to overwrite frozen evidence (`src/prepare_splits.py`, `src/integrity_report.py` default output, `run_phase1.bat`) | Those files | 5 tests in `tests/test_v1_guards.py`, one against the real v1 files |
| Class map between external datasets and the 15 classes | `manifests/external/class_map.csv`, `src/class_map.py` | 7 tests, including agreement with `docs/research/datasets.md` |
| External manifest builder: folder or pinned-commit source, per-file git-hash check, fixed exclusion rules, overlap flags, refuses to overwrite | `src/external_manifest.py` | 10 unit tests; 8 checks on the frozen manifests in `tests/test_external_frozen.py` |

| v2 model registry: five pinned ImageNet-1k weights, run-record description | `src/models_v2.py` | 6 tests; weights loaded on Kaggle (S-K1) |
| Manifest datasets with hash check; image folders from the environment | `src/data_v2.py` | 13 tests; every split v2 image found locally |
| v2 transforms: aspect-preserving evaluation, C0 training | `src/transforms_v2.py` | 6 tests |
| Matched-label metrics (full and restricted prediction spaces, gap) | `src/metrics_v2.py` | 8 tests, including a hand-computed example |
| Class-stratified, group-preserving paired bootstrap | `src/bootstrap.py` | 9 tests, including a binomial known answer |
| Resumable v2 training runner with run records and per-image logits | `src/train_v2.py` | 11 tests (bit-identical resume on CPU); Kaggle smoke run S-K1 |
| Stage and verify datasets by hash; Kaggle entry script | `src/platform_data.py`, `kaggle_kernels/train_v2/` | 4 tests; S-K1 |
| C3 (implemented, **not yet executed**): species head and channel orthogonal constraint for the four core models; plain 15-class checkpoint; C3 specification in the run configuration, checked on resume; per-term losses, the paper's largest cosine, skipped steps and peak GPU memory logged; species head read on PlantVillage validation only (DEC-016) | `src/c3.py`, `src/train_v2.py` | 17 tests in `tests/test_c3.py` (hand-computed losses, identity against the direct C × C computation, logit equality for all four models on CPU); 6 in `tests/test_train_c3.py` (record, bit-identical resume, refused specification change, strict reload through the robustness loader) |
| Checks before scoring: each outputs file against its record's hash and run identifier; seeds 41 to 43 exactly once per model and condition; p-values below the bootstrap resolution flagged | `src/score_external.py`, `src/compare_conditions.py` | 3 tests; all 63 saved v2 runs pass (2026-12-27) |

Test suite: 209 tests pass (2026-12-27).

## Known defects in existing code (not yet fixed)

- `src/run_phase2_benchmark.py` writes every checkpoint to
  `models/phase2/<model>/seed_<n>/best.pth` regardless of `--out-dir`, so
  different experiments overwrite one another.
- `src/training.py::mc_dropout_predict` is invalid for all benchmark models (now warns as deprecated).
- `src/transforms.py::get_val_transform` stretches images to a square, which
  distorts non-square external images (v2 uses `src/transforms_v2.py`).
- v1 runs are only saved when they complete (v2 runs resume).

## Not implemented

Calibration and uncertainty analysis, attribution maps, the vision-language
comparison, the feature-level ablation conditions of task 5.14 (species head
only, constraint only), the Colab entry notebook (withdrawn, DEC-008).

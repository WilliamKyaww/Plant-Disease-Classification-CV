# Evidence

What verifiably exists in this repository: tested capabilities, data facts and
executed experiments. Plans, proposals and written-but-unrun configurations do
not belong here (see `docs/checklists/` and `docs/research/protocol.md`).

Last verified: 2026-12-09.

## Executed experiments

| ID | Experiment | Run | Status | Artefacts |
| --- | --- | --- | --- | --- |
| H-P2 | Historical benchmark, protocol v1: ResNet18, ResNet50, EfficientNet-B0, ViT-Small/16 × seeds 41, 42, 43 on split v1 | 2026-03-11 to 2026-03-14, Colab Tesla T4 | Executed; frozen as historical in-distribution evidence | `results/phase2/runs/<model>/seed_<n>/`, `results/phase2/leaderboard.csv`, `results/phase2/analysis/` |
| H-S44 | EfficientNet-B0 seed-44 product candidate | 2026-07-17 | Executed for the separate product; **not dissertation evidence**; archive and weights are outside this repository and were not verified here | `src/export_model_release.py`, `Google Colab/mvp_efficientnet_release_candidate.ipynb` |

No protocol-v2 experiment has been executed. One protocol-v2 **smoke run** (a code check, not a result) is recorded below.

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

Test suite: 126 tests pass (2026-12-09).

## Known defects in existing code (not yet fixed)

- `src/run_phase2_benchmark.py` writes every checkpoint to
  `models/phase2/<model>/seed_<n>/best.pth` regardless of `--out-dir`, so
  different experiments overwrite one another.
- `src/training.py::mc_dropout_predict` is invalid for all benchmark models (now warns as deprecated).
- `src/transforms.py::get_val_transform` stretches images to a square, which
  distorts non-square external images (v2 uses `src/transforms_v2.py`).
- v1 runs are only saved when they complete (v2 runs resume).

## Not implemented

A scoring script for the external sets from saved logits (waits on task 1.14
and DEC-014), calibration and uncertainty analysis, attribution maps, the C1 to
C3 augmentation conditions, the vision-language comparison, the Colab entry
notebook.

# Evidence

What verifiably exists in this repository: tested capabilities, data facts and
executed experiments. Plans, proposals and written-but-unrun configurations do
not belong here (see `docs/checklists/` and `docs/research/protocol.md`).

Last verified: 2026-11-12.

## Executed experiments

| ID | Experiment | Run | Status | Artefacts |
| --- | --- | --- | --- | --- |
| H-P2 | Historical benchmark, protocol v1: ResNet18, ResNet50, EfficientNet-B0, ViT-Small/16 × seeds 41, 42, 43 on split v1 | 2026-03-11 to 2026-03-14, Colab Tesla T4 | Executed; frozen as historical in-distribution evidence | `results/phase2/runs/<model>/seed_<n>/`, `results/phase2/leaderboard.csv`, `results/phase2/analysis/` |
| H-S44 | EfficientNet-B0 seed-44 product candidate | 2026-07-17 | Executed for the separate product; **not dissertation evidence**; archive and weights are outside this repository and were not verified here | `src/export_model_release.py`, `Google Colab/mvp_efficientnet_release_candidate.ipynb` |

No protocol-v2 experiment has been executed.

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

Test suite: 69 tests pass (`.venv\Scripts\python.exe -B -m unittest discover -s tests`, 2026-11-12).

## Known defects in existing code (not yet fixed)

- `src/run_phase2_benchmark.py` writes every checkpoint to
  `models/phase2/<model>/seed_<n>/best.pth` regardless of `--out-dir`, so
  different experiments overwrite one another.
- `src/training.py::mc_dropout_predict` is invalid for all benchmark models.
- `src/transforms.py::get_val_transform` stretches images to a square, which
  distorts non-square external images.
- A run is only saved when it completes; an interrupted run is lost.

## Not implemented

Per-image prediction export, an evaluation loader for the external manifests,
matched-label evaluation, statistical comparison, calibration and uncertainty
analysis, attribution maps, augmentation conditions, the vision-language
comparison.

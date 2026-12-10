# Phase 01: Data Foundation

**Status:** In progress. **Target:** end of November 2026.

## Objective

Every dataset the study uses is frozen, hashed, mapped to the 15 classes and
screened for leakage before any model is trained on protocol v2.

## Why it exists

Split v1 divided leaves between training and test, and the external sets are
web-sourced with known duplicates and label conflicts. Results are only as
trustworthy as these files.

## Dependencies

Phase 00.

## Tasks

### PlantVillage (source)

- [x] **1.01** Vendor the upstream leaf map with its provenance.
      Evidence: `manifests/plantvillage/upstream/`.
- [x] **1.02** Leaf-grouping rules, measured against the leaf map and tested.
      Evidence: `src/leaf_groups.py`; 20 tests in `tests/test_leaf_groups.py`.
- [x] **1.03** Build and freeze split v2.
      Evidence: `manifests/plantvillage/splits/v2/`; 11 checks in
      `tests/test_split_v2_frozen.py`.
- [x] **1.04** Image index with SHA-256 and dHash for all 20,638 images.
      Evidence: `manifests/plantvillage/image_index.csv`.
- [x] **1.05** Stop `src/prepare_splits.py` and `run_phase1.bat` from
      overwriting the v1 split files; test that they refuse.
      Evidence: both refuse by default (exit code 2), as does
      `src/integrity_report.py` for `results/integrity_reports/`; 5 tests in
      `tests/test_v1_guards.py`, one running the real script against the real
      v1 files, whose hashes were unchanged afterwards.

### Class mapping

- [x] **1.06** Machine-readable class map: the 15 classes against each external
      dataset's class names, with match type (exact, conditional, unsupported).
      Test that it agrees with `FOLDER_METADATA` and with `docs/research/datasets.md`.
      Evidence: `manifests/external/class_map.csv` (Field-PV and PlantDoc),
      `src/class_map.py`; 7 tests in `tests/test_class_map.py`.

### External test sets

- [x] **1.07** External manifest builder: file list, SHA-256, dHash, source
      folder, mapped class, and the exclusion rules of `protocol.md` section 3.
      Unit tests on synthetic images.
      Evidence: `src/external_manifest.py` (reads a folder, or streams a pinned
      GitHub commit into memory and checks each file's git hash); 10 tests in
      `tests/test_external_manifest.py`.
- [x] **1.08** Field-PV manifest for the 15 classes (227 images), frozen.
      Evidence: `manifests/external/field_pv/v1/` from FPDR commit `58e393c`;
      227 images, all readable, all included; no duplicates within the set and
      no match with PlantVillage.
- [x] **1.09** PlantDoc manifest for the supported classes, train and test
      folders pooled, frozen. Confirm by viewing that the files are whole images.
      Evidence: `manifests/external/plantdoc/v1/` from commit `5467f60`; 1,100
      images in our classes, 1,023 included (56 copies with conflicting labels
      and 21 further copies excluded). A seeded sample of 24 viewed: whole
      images (plants, several leaves, collages, watermarks), not leaf crops.
- [x] **1.10** Duplicate screening across PlantVillage, PlantDoc and Field-PV
      (SHA-256 and dHash); record the counts; apply the exclusion rule.
      Evidence: no PlantDoc or Field-PV image matches PlantVillage; 23 PlantDoc
      images also appear in Field-PV (`also_in` column), 6 of them with a
      different label. All 41 dHash-only duplicate groups in PlantDoc and all
      23 overlaps were checked by eye: every one is the same photograph.
  - DEC-014 accepted 2026-12-09: the 6 are not scored in either set
    (`src/data_v2.py::excluded_from_scoring`; `docs/research/external-test-sets.md`).
- [ ] **1.11** PLD: find the authors' release, licence, per-class counts and
      capture conditions; decide to use or drop it; manifest if used.
- [ ] **1.12** Shabrina et al.: confirm from the article that "phytophthora" is
      late blight; manifest for the two usable classes if used.
- [x] **1.13** Datasets available on the training platform and verified there
      against the manifests by hash.

### Documentation

- [x] **1.14** `docs/research/datasets.md` updated with verified counts,
      exclusions and licences; minimum class support fixed in `protocol.md`.
      Minimum 5 images, accepted 2026-12-09. The potato sets are covered by
      1.11 and 1.12.

## Acceptance criteria

- [ ] No image is shared between PlantVillage train, validation, test and any
      external test set, by SHA-256 and by the dHash rule.
- [ ] Every external image has a recorded source, hash and mapped class; every
      exclusion names the rule that removed it.
- [ ] Rebuilding each manifest from the raw files reproduces the recorded hashes.

## Gate

- [ ] All required tasks `[x]` (1.11 and 1.12 may end in a recorded decision to
      drop the dataset).
- [ ] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated.

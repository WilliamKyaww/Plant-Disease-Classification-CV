# Phase 02: Pipeline

**Status:** Tasks done 2026-12-09 (smoke run S-K1; 2.14 withdrawn). Gate open only on resumption shown on the GPU. **Target:** early December 2026.

## Objective

Training and evaluation code for protocol v2, proven end to end by a smoke run
on a hosted GPU, with complete run records.

## Why it exists

The v1 runner overwrites checkpoints across experiments, loses interrupted runs,
saves no per-image outputs and does not record which pretrained weights were
used. None of the 12 historical runs can be re-examined for those reasons.

## Dependencies

Phase 01, tasks 1.01 to 1.04 (split v2). External manifests are needed for the
evaluation part of the smoke run.

## Tasks

### Models

- [x] **2.01** Model registry v2 with the five pinned weight identifiers
      (DEC-004); the identifier is recorded in every run. Tests: output shape,
      parameter count, unknown name rejected.
- [x] **2.02** Confirm on the GPU platform that all five weight sets load;
      record the checksum of each downloaded file.

### Data

- [x] **2.03** Dataset class reading the manifest CSVs for PlantVillage v2 and
      external sets, with data roots taken from the environment so the same code
      runs on Kaggle, Colab and locally.
- [x] **2.04** Check the images on the platform against
      `manifests/plantvillage/image_index.csv` by hash before training.
- [x] **2.05** Training transform for C0 and one deterministic evaluation
      transform (resize the shorter side, centre crop). Test: evaluation output
      is identical on repeat and contains no augmentation.

### Training

- [x] **2.06** Runner with a fixed-epoch schedule, warm-up, mixed precision,
      class-weighted cross-entropy and full seed control.
- [x] **2.07** Checkpoint every epoch and resume after interruption. Test: an
      interrupted smoke run resumes to the same final state.
- [x] **2.08** Experiment identifier in every output path; smoke runs under a
      `smoke-` identifier; a completed run is never overwritten.
- [x] **2.09** Run record: weight identifier, hyperparameters, library versions,
      GPU, code commit and clean-tree flag, manifest hashes, history, checkpoint
      hash, wall-clock time.

### Evaluation

- [x] **2.10** Per-image logits saved for every evaluation set, keyed by image
      path and manifest hash.
- [x] **2.11** Metrics: accuracy, macro-F1 over supported classes, per-class
      precision, recall, F1 and support, confusion matrix; 15-way and restricted
      prediction spaces; matched source score. Tests: class-index mismatch,
      unsupported classes, zero denominators.
- [x] **2.12** Paired bootstrap intervals, resampling leaf groups for
      PlantVillage and images for external sets. Test on synthetic data with a
      known answer.

### Platform

- [x] **2.13** Kaggle entry notebook (thin): fetch the code at a stated commit,
      attach the datasets, verify hashes, run a queue of runs unattended, export
      the run records.
- [x] **2.14** ~~Colab entry notebook (thin) with Drive persistence, as the
      secondary route.~~ Withdrawn 2026-12-09 by the owner: Kaggle's 30 GPU hours
      a week cover the estimate; revisit only if Kaggle becomes unusable (DEC-008).
- [x] **2.15** Smoke run on a GPU: one model, one epoch, a small subset, outputs
      only under `smoke-`.

### Clean-up

- [x] **2.16** Mark `mc_dropout_predict` as deprecated with the reason; leave
      v1 code otherwise unchanged.

## Acceptance criteria

- [~] One smoke run yields a complete run record, checkpoint, per-image outputs
      and metrics, and resumes correctly after being interrupted.
      (S-K1 shows all but resumption on the GPU; resumption is shown on CPU by
      `tests/test_train_v2.py` and is checked again by the first interrupted Kaggle session)
- [x] Nothing under `results/phase2/`, `CSV/` or `models/phase2/` changes.
- [x] ~~The same commands run on Kaggle and on Colab.~~ Kaggle only (2.14 withdrawn);
      the code in `src/` stays platform-neutral and runs locally.

## Gate

- [ ] All tasks `[x]`.
- [x] Tests pass.
- [ ] `EVIDENCE.md`, `STATE.md` and the journal updated; the smoke run is
      recorded as a smoke run, not as a result.

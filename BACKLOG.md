# Backlog

Incomplete work only. Verified outcomes move to `EVIDENCE.md`; history goes in
the journal. Each item states its acceptance condition.

## P0 - Blocks the December baseline

- [ ] **Owner decisions** listed in `STATE.md` (condition ladder, uncertainty
      method, GPU route, documentation move, Git). Done when recorded in
      `DECISIONS.md`.
- [ ] **PlantDoc manifest.** File list with SHA-256 and dHash, class mapping to
      the 15 classes, exclusion rules (conflicting-label duplicates, classes
      below the minimum support), duplicate screening against PlantVillage.
      Done when a frozen manifest and tests exist.
- [ ] **Field-PV manifest.** Same as above for the 227 images of our classes,
      fetched from the FPDR repository without cloning the synthetic data.
- [ ] **Evaluation harness.** One aspect-preserving deterministic transform;
      per-image logits saved with image identifiers; matched-label metrics with
      the 15-way and restricted prediction spaces; checkpoint hash recorded.
      Done when tests cover class-index mismatch, unsupported classes and zero
      denominators.
- [ ] **Training runner v2.** Registry with the five pinned weight identifiers;
      checkpoint path includes the experiment identifier; fixed-epoch schedule;
      run record with library versions, weight identifier, split hashes and code
      commit; a run survives interruption. Done after a smoke run on Colab or
      Kaggle that writes nothing into `results/phase2/`.
- [ ] **Protocol numbers.** Fix epochs, learning-rate check, minimum class
      support and bootstrap settings in `protocol.md` before any baseline run.
- [ ] **C0 baselines.** Four core models and the reference model, seeds 41 to
      43, on split v2, evaluated on PlantVillage test, PlantDoc and Field-PV.
- [ ] **January deliverable** (due 13 January 2027): draft table of contents,
      technical chapter, revised workplan. Agree content with the supervisor.

## P1 - Important next work

- [ ] Literature notes, recent work first: Wei et al. 2024, Salman et al. 2025,
      Mohanty et al. 2016, Noyan 2022, Kumar et al. 2022, the CNN-versus-
      transformer robustness papers, BioCLIP, and a search for 2024 to 2026
      cross-dataset plant disease studies.
- [ ] Leaf masks from the upstream segmented images, with a check that lesions
      survive background replacement.
- [ ] Conditions C1 and C2, the component ablation, then C3 (design note first:
      how the orthogonal constraint is defined for transformer features).
- [ ] Frozen CLIP-style zero-shot comparison with prompts fixed in advance.
- [ ] Linear-probe diagnostic for the four core models.
- [ ] Statistics, calibration and uncertainty analysis; attribution figures.
- [ ] Verify access, licence and label meaning for PLD and the Shabrina et al.
      potato dataset; build manifests if they pass.
- [ ] Guard `src/prepare_splits.py` and `run_phase1.bat` against overwriting the
      v1 split; mark `mc_dropout_predict` deprecated.

## P2 - Useful later

- [ ] Added-field-data experiment with a matched-size control (needs PlantWild
      de-duplicated against the test sets).
- [ ] LoRA against linear probing and full fine-tuning on the two transformers.
- [ ] ImageNet-21k against ImageNet-1k weights for ViT-Small.
- [ ] Box-cropped PlantDoc leaves as a second evaluation view.
- [ ] A faithful single-model reproduction of Gui et al. (segmented inputs,
      their optimiser and schedule) as an anchor for the adapted method.
- [ ] Free disk space: decide where the 0.5 GB of smoke and stale checkpoints
      under `models/` should live.

## Icebox

- [ ] Object detection, severity grading, a demo application, mixture-of-experts
      models, test-time adaptation, synthetic image generation.

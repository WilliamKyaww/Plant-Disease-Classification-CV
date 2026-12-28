# State

## Current phase

- **Repository:** Plant-Disease-Classification-CV (dissertation; the local folder keeps its old name, Plant Disease Detection CV)
- **Project stage:** Protocol v2
- **Active phase:** [Phase 05: Methods](docs/checklists/phase-05-methods.md)
  (Phase 01 left open: potato sets deferred past January)
- **Status:** In progress: C0 to C2 and the four-model ablation done; C3
  decided (DEC-016) and implemented, not yet run
- **Date updated:** 2026-12-27

## In progress

**Phase 03 complete** (run C0-1, `EVIDENCE.md`; 2026-12-10). PlantVillage test
macro-F1 0.99 for every model; PlantDoc 0.14 to 0.24; Field-PV 0.22 to 0.33.
No CNN-versus-transformer difference at C0; on PlantDoc the two size-matched
pairs differ in opposite directions.

**Phase 05 active:** C1 complete (run C1-1): small gains, one significant
(ConvNeXt-Tiny on PlantDoc). Tier A robustness test of C1 done
(`pdd-robustness` version 2). **C2 complete** (run C2-1, training kernel
version 6, 10.2-hour session): every model gains significantly on both
external sets over C1 (PlantDoc +0.06 to +0.14 macro-F1, Field-PV +0.17 to
+0.23). Tier A robustness test of C2 done (run R-C2). Similar-colour
stress test done (run S-BG1): C0 and C1 lose 25 to 47 points on unseen
backgrounds, most on similar colours; C2 loses 1 to 2. Component ablation done (run AB-1): each part helps alone,
C2 beats both, and the gains roughly add up; background replacement matters
more on PlantDoc, leaf resizing more on Field-PV. Robustness test of the
ablation models done (run R-AB).

**Ablation on four models done** (task 5.23; training kernel version 8,
15 December, 8.2 hours; re-scored 27 December, run AB-1 in `EVIDENCE.md`).
The pattern holds for all four models. On Field-PV, leaf resizing alone
nearly matches C2 for ConvNeXt-Tiny. Robustness test of all 24 ablation
models done (`pdd-robustness` version 5, 27 December; R-AB): leaf resizing
alone gives C2's robustness gains for all four.

**C3 decided and implemented** (DEC-016, the owner's decisions of
15 December, recorded 27 December; `docs/research/c3-design.md` version 2;
`src/c3.py`, 209 tests pass). Not yet run.

**Next, one Kaggle session at a time:**

1. Done: robustness version 5 (R-AB on four models).
2. Done: C3 smoke run S-C3 (training version 9, passed; `EVIDENCE.md`).
3. **C3 runs.** Version 10 (23:27 to 08:48, 9.35 hours) completed 10 of 12;
   ResNet50 and ViT-Small seed 43 were skipped by the time budget. Their
   records and outputs are hash-checked and in `results/v2/c3/runs/`;
   checkpoints staged in `pdd_kaggle_outputs/upload_c3_ckpt/`. **Running:
   version 11**, the two skipped runs (pushed 12:21 on 28 December; watcher
   `v11`). When it ends: copy its two runs the same way, upload all 12
   checkpoints as private dataset `pdd-c3-checkpoints`, then score. No C3
   score has been computed yet; scoring waits for all 12.
4. Then score C3 against C2 (`score_external`, `compare_conditions`,
   `coarse_tasks`; Holm across 8), run the robustness and stress tests on the
   C3 models, and launch the 24 runs of task 5.14. This week's quota after
   C3 is about 18 hours (used: robustness 0.5, smoke 0.74, C3 about 10.6), so
   one 12-run session of 5.14 fits before the reset at about midnight on
   1/2 January, and the rest after it. Task 5.14's conditions are not
   implemented yet: they are C3 with one of the two terms removed, and
   need a short design addendum (identifiers and the record) before coding.

Weekly quota resets about midnight between Friday and Saturday (UK); the
last reset was about midnight on 25/26 December.

Waiting on the owner: DEC-015 tiers C and D (real-world testing in winter,
after Derby College), and whether to track the run records in Git (see open
question 5).

Evidence so far: smoke run S-K1, learning-rate check LR-1, baselines C0-1,
C1-1, C2-1, robustness R-C0, R-C1 and R-C2, stress test S-BG1, ablation AB-1
(four models), robustness R-AB (four models).
Repository: `WilliamKyaww/Plant-Disease-Classification-CV`.

On Kaggle: private dataset `williamkyaww/pdd-plantvillage-15class` (20,638
images); private kernel `williamkyaww/pdd-train-v2`. PlantDoc and Field-PV are
downloaded from their pinned commits and verified inside each session, not
re-hosted (32 PlantDoc file names contain `?`; neither source has a licence
file).

Learning rates fixed by the check (protocol section 6): ResNet50 3e-4,
ConvNeXt-Tiny 1e-4, ViT-Small 3e-5, Swin-Tiny 1e-4, EfficientNet-B0 3e-4.
Colab notebook withdrawn; Kaggle environment pinned (DEC-008 amendment).

Minimum class support for external sets fixed at 5 images (1.14, accepted
2026-12-09): PlantDoc scored on 12 classes, Field-PV on 15.

## Authorised scope

Agreed by the owner (see `DECISIONS.md`):

- Leaf-grouped PlantVillage split v2; v1 untouched (DEC-003).
- Core models ResNet50, ConvNeXt-Tiny, ViT-Small/16, Swin-Tiny on ImageNet-1k
  weights; EfficientNet-B0 as a baseline-only reference (DEC-004).
- Four conditions, C0 to C3, on all four core models, with a component ablation
  on two of them (DEC-011), and a bounded zero-shot vision-language comparison.
- Uncertainty by seed ensembles and calibration measures (DEC-012).
- Free compute only: Kaggle for training, Colab as the secondary route (DEC-008).
- Classification only.
- Routine, reversible implementation work inside this repository, following the
  phase checklists.

## Working rules

- **Kaggle: CLI only.** Use the `kaggle` command-line tool in the terminal
  (datasets, kernels push/status/output). No MCP connectors are configured for
  Kaggle, Colab or Jupyter (owner's decision, 2026-12-09). The token is read
  from `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`; never write it into the
  repository or a log.

Authorised without asking (owner, 2026-12-10): routine commits and pushes to
`main`; Kaggle GPU runs within the agreed plan (the phase checklists and
accepted decisions) and the free weekly quota; uploading project data or
checkpoints as private Kaggle datasets.

Still needs the owner first: deleting files or Kaggle resources; spending
money; changing the plan or scope (anything that needs a new or changed entry
in `DECISIONS.md`); new tooling, connectors or services; force pushes or
rewriting history.

## Completed recently

- 2026-11-12: Field-PV and PlantDoc manifests frozen from pinned commits
  (`manifests/external/`), screened against PlantVillage and each other; class
  map; v1 scripts guarded; 69 tests pass.
- 2026-11-12: documentation moved to `docs/`; historical material under
  `docs/history/`; phase checklists created (`docs/checklists/`); DEC-008,
  DEC-011 and DEC-012 accepted.
- 2026-11-11: split v2 built, frozen and tested
  (`manifests/plantvillage/splits/v2/`; 37 tests pass).
- 2026-11-11: read-only audit of the repository, notes and literature
  (`EVIDENCE.md`, `docs/journal/2026-11-11.md`).
- 2026-11-11: Gui et al. (2021) read in full
  (`docs/research/papers/gui2021-fpdr.md`).

## Open questions for the owner

1. **DEC-014.** Resolved 2026-12-09: the six photographs labelled differently in
   PlantDoc and Field-PV are not scored in either set.
2. **Kaggle account.** Resolved 2026-12-09: phone-verified (the notebook editor
   offers GPU T4 x2 and internet); 30 GPU hours and 20 TPU hours a week, none
   used (see the journal).
3. **Other local folders.** `code archives/` (old notebook copies), the empty
   `experiments/` and `.sixth/` folders, `phase2_artifacts_export.zip`, and
   about 0.5 GB of smoke and stale checkpoints under `models/` are still where
   they were. Say if any should move or go.
4. **Drive sharing.** The `PlantVillage` Drive folder, including the seed-44
   product candidate, is readable by anyone holding the link.
5. **Run records are not in Git** (found 27 December). The `.gitignore` rule
   `runs/` also matches `results/v2/*/runs/`. So the run records and
   per-image outputs of every v2 condition (345 files, 35.6 MB) exist only on
   the laptop and in the Kaggle outputs, although `EVIDENCE.md` cites them.
   Proposed: change the rule to `/runs/` and commit the records (adds
   35.6 MB to the public history), or keep them out and attach them as a
   private Kaggle dataset. The owner decides.

## Risks

- PlantDoc and Field-PV are both web-sourced and share 23 photographs, so they
  are not fully independent tests; both carry some wrong labels.
- Field-PV has 8 to 37 images per class; per-class estimates on it will be wide.
- Free GPU quota is not guaranteed; runs must survive interruption.

## Proposed next steps

1. The Kaggle queue under "In progress" (robustness version 5, C3 smoke run,
   C3, then task 5.14).
2. Phase 04 in parallel: the January deliverable (due 13 January 2027).
3. Phase 01, tasks 1.11 and 1.12 (potato field sets), deferred past January.

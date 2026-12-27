# State

## Current phase

- **Repository:** Plant-Disease-Classification-CV (dissertation; the local folder keeps its old name, Plant Disease Detection CV)
- **Project stage:** Protocol v2
- **Active phase:** [Phase 02: Pipeline](docs/checklists/phase-02-pipeline.md)
  (Phase 01 left open: 1.14 minimum class support; potato sets deferred past January)
- **Status:** In progress (all tasks done except 2.14, the Colab notebook; GPU smoke run S-K1 passed)
- **Date updated:** 2026-12-09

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
ablation models done (run R-AB). Ablation being extended to ConvNeXt-Tiny and
Swin-Tiny (task 5.23; training kernel version 8, launched 15:33 on 15 December). When version 8 finishes: copy its run records to`nresults/v2/ablation/runs`, upload its 12 checkpoints (add them to`npdd-ablation-checkpoints` as a new version, or a new dataset), run the`nrobustness kernel on all 24 ablation models, re-score the ablation on four`nmodels and update run AB-1 and the owner's `Results/Ablation Results.md`.`nThen: the owner's decisions on the C3 design after Astra's review
(`docs/reviews/2026-12-12-c3-design-astra.md`), then C3 code and runs. Quota resets about midnight between Friday
and Saturday (UK). Waiting on the owner: DEC-015 (real-world testing in winter), raised
by the supervisor's mark guide on 10 December.

Evidence so far: smoke run S-K1, learning-rate check LR-1, baselines C0-1,
C1-1, C2-1, robustness R-C0, R-C1 and R-C2, stress test S-BG1, ablation AB-1.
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

## Risks

- PlantDoc and Field-PV are both web-sourced and share 23 photographs, so they
  are not fully independent tests; both carry some wrong labels.
- Field-PV has 8 to 37 images per class; per-class estimates on it will be wide.
- Free GPU quota is not guaranteed; runs must survive interruption.

## Proposed next steps

1. Phase 01, tasks 1.11 and 1.12: verify the two potato field sets (access,
   licence, label meaning); build manifests if they pass.
2. Phase 01, task 1.14: fix the minimum class support in the protocol.
3. Phase 02: evaluation harness and the v2 training runner, then a smoke run on
   Kaggle.
4. Phase 04 in parallel: literature notes, recent work first, and agreeing the
   January deliverable with the supervisor.

# State

## Current phase

- **Repository:** Plant Disease Detection CV (dissertation)
- **Project stage:** Protocol v2
- **Active phase:** [Phase 02: Pipeline](docs/checklists/phase-02-pipeline.md)
  (Phase 01 left open: 1.10 waits on DEC-014; potato sets deferred past January)
- **Status:** In progress (all tasks done except 2.14, the Colab notebook; GPU smoke run S-K1 passed)
- **Date updated:** 2026-12-09

## In progress

The v2 pipeline is on GitHub (`2dc8baf`, repository now
`WilliamKyaww/Plant-Disease-Classification-CV`) and ran end to end on a Kaggle
T4 (smoke run S-K1, `EVIDENCE.md`). The smoke evidence is committed under
`results/v2/smoke/2026-12-09-kaggle-v1/` (`049016a`). Nothing is mid-change.

On Kaggle: private dataset `williamkyaww/pdd-plantvillage-15class` (20,638
images); private kernel `williamkyaww/pdd-train-v2`. PlantDoc and Field-PV are
downloaded from their pinned commits and verified inside each session, not
re-hosted (32 PlantDoc file names contain `?`; neither source has a licence
file).

Phase 03 started: the learning-rate check (3.02; 15 runs, two per Kaggle
session at once) is set up in `kaggle_kernels/train_v2/` and protocol section 6.
Colab notebook withdrawn; Kaggle environment pinned (DEC-008 amendment).

Waiting on the owner: the minimum class support for scoring external sets
(1.14; proposed 5, which leaves PlantDoc's Spider Mites class with 2 images
unscored) and DEC-014 (six photographs labelled differently in PlantDoc and
Field-PV).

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

Not authorised without asking: Git commits or pushes; deleting files; any GPU
training beyond a smoke run; new tooling, connectors or paid services.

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

1. **DEC-014 (proposed).** Six photographs appear in both PlantDoc and Field-PV
   with different labels. Recommendation: leave them out of scoring in both
   sets.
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

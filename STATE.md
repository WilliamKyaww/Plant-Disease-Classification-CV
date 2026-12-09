# State

## Current phase

- **Repository:** Plant Disease Detection CV (dissertation)
- **Project stage:** Protocol v2
- **Active phase:** [Phase 01: Data foundation](docs/checklists/phase-01-data-foundation.md)
- **Status:** In progress (tasks 1.01 to 1.09 done; 1.10 waits on DEC-014; potato sets next)
- **Date updated:** 2026-12-09

## In progress

Nothing is mid-change. The last completed slice froze the Field-PV and PlantDoc
manifests and guarded the v1 scripts against overwriting evidence.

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

- **Kaggle: CLI first.** Use the `kaggle` command-line tool in the terminal
  (datasets, kernels push/status/output, quotas) whenever it can do the job.
  Use the Kaggle or Colab MCP tools only for what the CLI cannot do, because
  MCP tool listings and responses consume far more context tokens. The token is
  read from `KAGGLE_API_TOKEN` or `~/.kaggle/access_token`; never write it into
  the repository or a log.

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

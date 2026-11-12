# State

## Current phase

- **Repository:** Plant Disease Detection CV (dissertation)
- **Project stage:** Protocol v2 set-up
- **Active phase:** Data foundation: splits, dataset manifests, evaluation rules
- **Status:** In progress
- **Date updated:** 2026-11-12

## In progress

Nothing is mid-change. The last completed slice built and froze PlantVillage
split v2 and set up these working documents.

## Authorised scope

Agreed by the owner on 2026-11-11 (see `DECISIONS.md`):

- Build and use a leaf-grouped PlantVillage split v2; keep v1 untouched.
- Core models ResNet50, ConvNeXt-Tiny, ViT-Small/16, Swin-Tiny on ImageNet-1k
  weights; EfficientNet-B0 as a baseline-only reference.
- The "stronger core" study, including a bounded frozen CLIP-style comparison.
- Classification only.
- Routine, reversible implementation work inside this repository.

Not authorised without asking: Git commits or pushes; moving or deleting
existing files; downloading external datasets; any GPU training; new tooling,
connectors or paid services.

## Completed recently

- 2026-11-11: read-only audit of the repository, notes and literature
  (`EVIDENCE.md`, `Documentation/journal/2026-11-11.md`).
- 2026-11-11: split v2 built, frozen and tested
  (`manifests/plantvillage/splits/v2/`; 37 tests pass).
- 2026-11-11: Gui et al. (2021) read in full; PDF stored locally
  (`Documentation/research/papers/gui2021-fpdr.md`).
- 2026-11-11: both Drive folders checked; the 12 historical checkpoints are not
  in them.

## Blockers and open questions for the owner

1. **Condition ladder (DEC-011, proposed).** Approve C0 to C3 on all four
   models (60 core runs) or keep the 48-run plan of DEC-005.
2. **Uncertainty method (DEC-012, proposed).** Seed ensembles and calibration
   rather than Monte Carlo dropout.
3. **GPU route and budget (DEC-008, open).** Free Kaggle, Colab Pro, or a
   university GPU.
4. **Documentation move (proposed).** Move `Documentation/plans`, `phase1`,
   `phase2`, `phase3`, `archive`, `docs` and `context/project-context.md` under
   `Documentation/history/`, layout preserved. Nothing else moves.
5. **Git.** Whether to commit this work on a branch.
6. **Drive sharing.** The `PlantVillage` Drive folder, including the seed-44
   product candidate, is readable by anyone holding the link; earlier notes say
   that candidate should stay private.

## Risks

- PlantDoc, Field-PV and PlantWild are all web-sourced; duplicates across them
  and against PlantVillage are unmeasured until the files are downloaded.
- Field-PV has 8 to 37 images per class; per-class estimates on it will be wide.
- Colab or Kaggle quota interruptions; a run is currently lost if interrupted.

## Proposed next steps

1. Owner answers the open questions above.
2. External dataset manifests for PlantDoc and Field-PV: file lists, hashes,
   class mapping, exclusion rules, and duplicate screening against PlantVillage
   (needs about 1 GB on Drive or Kaggle, not on the laptop).
3. Evaluation harness: one deterministic transform, per-image outputs,
   matched-label scoring, checkpoint identity, tests.
4. Training runner for protocol v2: model registry with pinned weights,
   per-experiment checkpoint paths, fixed schedule, complete run records,
   interruption-safe saving; smoke run only.
5. Fix the remaining numeric protocol details in
   `Documentation/research/protocol.md`, then run the C0 baselines.
6. Literature notes, most recent work first, for the January deliverable.

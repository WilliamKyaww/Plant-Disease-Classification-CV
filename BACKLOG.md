# Backlog

Work that does not belong to a phase checklist yet. Phase tasks live in
`docs/checklists/` and are not repeated here. Verified outcomes move to
`EVIDENCE.md`; history goes in the journal.

Active checklist: [Phase 01: Data foundation](docs/checklists/phase-01-data-foundation.md).

## Owner actions

- [x] Confirm a phone-verified Kaggle account and note its weekly GPU quota
      (2026-12-09: verified; 30 GPU hours a week).
- [ ] Agree the content and length of the January deliverable with the
      supervisor (also task 4.01).
- [ ] Decide whether the `PlantVillage` Drive folder should stay shared by link.
- [ ] Decide where `code archives/`, `phase2_artifacts_export.zip` and the 0.5 GB
      of smoke and stale checkpoints under `models/` should live.

## Technical debt

Intentional compromises with an observable cost.

| Debt | Cost | Revisit when |
| --- | --- | --- |
| The v1 runner (`src/run_phase2_benchmark.py`) writes checkpoints to one path regardless of `--out-dir` | Any reuse of it overwrites earlier weights | It is left as the historical runner; the v2 runner replaces it (task 2.08) |
| `src/transforms.py::get_val_transform` stretches images to a square | Distorts non-square external images | Replaced for v2 by task 2.05; the v1 function stays for the record |
| `README.md` still documents the v1 workflow below its status block | A reader may follow obsolete steps | Rewritten in task 8.09, or earlier if it causes confusion |
| Paths inside `docs/history/` point at the old layout (`Markdown Files/`, `Documentation/`) | Historical links are stale | Not fixed on purpose: they describe the repository as it was |

## Research questions not yet assigned to a phase

- Is there a camera-captured tomato or pepper field dataset with exact labels?
  All current tomato and pepper test images are web-sourced.
- Do 2024 to 2026 papers report PlantVillage-to-PlantDoc results for ConvNeXt,
  Swin or DINO-style features that should be cited as reference points?
- Does Tomato Late Blight act as a catch-all because of its greenhouse capture
  series (GHLB, 668 of 1,308 training images)? At C0 it takes 35% (PlantDoc) and
  53% (Field-PV) of predictions. Tests: Grad-CAM on background against leaf;
  accuracy on the PlantVillage test split by capture series; whether C2
  (background replacement) reduces the share. Assign to phase 06 (task 6.11).
- How should the orthogonal constraint treat signed transformer features
  (largest similarity or largest absolute similarity)? To be settled in the
  phase 05 design note.

## Deferred

Candidates for phase 07 are listed in
[phase-07-optional-extensions.md](docs/checklists/phase-07-optional-extensions.md).

- [ ] Extend the component ablation (A-BR, A-LR) to ConvNeXt-Tiny and Swin-Tiny:
      12 runs, about 8 Kaggle hours. Optional (owner, 2026-12-12); the planned
      ablation (DEC-011) covers ResNet50 and ViT-Small. If run, use the frozen
      recipe and code of run AB-1 and report the results whatever they show.

## Icebox

Not planned. Promote only with a decision in `DECISIONS.md`.

- [ ] Object detection, severity grading, a demo application, mixture-of-experts
      models, test-time adaptation, synthetic image generation.
- [ ] YOLO in any form, including a detect-then-classify step on the web test
      images. The owner decided on 10 December to keep it out entirely; the
      supervisor's YOLO mention on 4 December was a suggestion. Future-work
      section of the report only. Background replacement does not need it: its
      masks come from PlantVillage's segmented images.
- [ ] Recovering and re-evaluating the 12 historical checkpoints, should copies
      ever surface.

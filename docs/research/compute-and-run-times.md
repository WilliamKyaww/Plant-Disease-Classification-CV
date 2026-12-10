# Compute and run times

- **Written:** 2026-12-09, updated as runs complete
- **Sources:** run records under `results/v2/` (field `train_seconds`, per-epoch
  `seconds`), Kaggle session logs, `EVIDENCE.md` (S-K1, LR-1, H-P2)

A copy is kept outside the repository, in
`Documents/University/Dissertation/Agent Notes/Experiment Notes/`, for supervisor meetings
and the report.

## 1. Short answer

On one Kaggle T4 GPU, one training run of 20 epochs on PlantVillage takes:

| Model | Minutes per epoch | One 20-epoch run |
| --- | --- | --- |
| ResNet50 | 1.4 | about 28 minutes |
| ViT-Small/16 | 1.4 | about 28 minutes |
| Swin-Tiny | 1.7 | about 34 minutes |
| ConvNeXt-Tiny | 1.7 | about 34 minutes |

Kaggle gives two T4 GPUs per session and the project trains one run on each at
the same time, so a session finishes about twice as many runs as one GPU would.
The whole core study (about 75 runs, including the learning-rate check) needs roughly 20 hours of Kaggle session
time, against a free quota of 30 hours a week.

## 2. Hardware and software

| Item | Value |
| --- | --- |
| Platform | Kaggle notebooks, free tier, private kernel `williamkyaww/pdd-train-v2` |
| GPU | 2 × NVIDIA Tesla T4 (16 GB each), one run per GPU |
| CPU for data loading | 2 loader workers per run |
| Software (pinned) | Python 3.13.16, PyTorch 2.11.0 (CUDA 13.0), torchvision 0.26.0, timm 1.0.30 |
| Precision | Mixed precision (float16) |
| Quota | 30 GPU hours a week; a session can last at most 12 hours |
| Training set | PlantVillage split v2 training partition, 14,250 images, 224 × 224, batch 32 |

Each epoch also scores the 3,101 PlantVillage validation images. The times
above include that. Final evaluation after training takes about 10 to 15
seconds for the validation set. With PlantDoc and Field-PV added it is still
well under a minute per run.

## 3. Measured so far

### Smoke run S-K1 (code check)

- 1 run, ResNet50, 1 epoch on 120 images.
- Whole session 3.5 minutes, including checking all 20,638 PlantVillage images
  and downloading and checking PlantDoc and Field-PV.

### Learning-rate check LR-1 (10 epochs each; 12 runs for the four models, 3 for a model since dropped)

| Model | Training time per run (minutes) at 3e-5 / 1e-4 / 3e-4 |
| --- | --- |
| ConvNeXt-Tiny | 17.3 / 17.1 / 17.1 |
| Swin-Tiny | 17.1 / 17.1 / 17.1 |
| ViT-Small/16 | 14.5 / 14.1 / 13.8 |
| ResNet50 | 14.0 / 14.1 / 14.0 |

- 214 minutes of training in total, finished in a **128-minute session**
  because two runs trained at once.
- About 4 minutes of each session go on set-up: downloading the code and
  checking the datasets.
- The learning rate barely changes the run time. The model architecture does.

### C0 baselines C0-1 (20 epochs each; 12 runs for the four models, 3 for a model since dropped)

- Per run: ResNet50 27 minutes, ViT-Small 26 to 29,
  ConvNeXt-Tiny 32, Swin-Tiny 35.
- 7.2 hours of training in a **4.0-hour session**, as estimated.

### C1 runs C1-1 (12 runs, 20 epochs each)

- 9.8 hours of training in a 5.1-hour session: about 60% slower than C0,
  because the extra augmentation runs on the CPU while the GPU waits. Expect
  C2 (background replacement) to be at least as slow.

### C2 first attempt (kernel version 5, failed)

- Session 21:22 to 21:49 on 10 December: about 27 minutes of quota, no
  training.
- Cause: the entry script located PlantVillage by its class folder names, and
  the leaf-mask dataset has the same folders. The photo check found 0 of 20,638
  images and stopped the session. Fixed in commit `96ce187` (the locator now
  requires `.JPG` photos) and re-run as version 6.

### C2 runs C2-1 (kernel version 6, 12 runs, 20 epochs each)

- Launched 21:56 on 10 December. Estimate about 6 hours of session time: the
  C2 augmentation costs about 18 ms of CPU per image locally, against 7 ms for
  C1.

### Robustness sessions (kernel `pdd-robustness`)

- Version 1 (C0 models) and version 2 (C1 models): about 20 minutes each, of
  which most is testing 12 checkpoints on 12 corruptions at 5 strengths.

### Historical benchmark H-P2 (March 2026, protocol v1, for comparison)

- 12 runs on Google Colab, one T4, 30-epoch schedule with early stopping.
- 23 to 37 minutes per run, 6.0 GPU hours in total. These figures are on the
  old split and are not comparable as results.

## 4. Estimates for what is left

These are estimates from the measured minutes per epoch. Augmentation in C1 to
C3 runs on the CPU and may slow data loading. Background replacement in
particular is unmeasured, so those rows could be higher.

| Block | Runs | Training time | Session time (two GPUs) | Status |
| --- | --- | --- | --- | --- |
| Smoke run | 1 | under 1 minute | 3.5 minutes | Done |
| Learning-rate check | 15 | 3.6 hours | 2.1 hours | Done |
| C0 baselines (4 models, 3 seeds; 3 extra runs of a model since dropped) | 15 | 7.2 hours (measured) | 4.0 hours (measured) | Done |
| C1 basic augmentation | 12 | 9.8 hours (measured) | 5.1 hours (measured) | Done |
| C2 first attempt (failed at setup) | 0 | none | 0.45 hours (measured) | Failed |
| C2 leaf-aware augmentation | 12 | about 11 hours | about 6 hours | Running (version 6) |
| C3 feature-level methods | 12 | 6.2 hours or more | about 3.3 hours or more | Phase 05 |
| Component ablation (ResNet50, ViT-Small) | 12 | 5.6 hours | about 3 hours | Phase 05 |
| **Total** | **79** | **about 35 hours** | **about 20 hours** | |

### Weekly quota used (week of 7 December 2026)

| Session | Quota used |
| --- | --- |
| Smoke run, learning-rate check, C0, C1 | about 11.3 hours |
| Robustness versions 1 and 2 | about 0.7 hours |
| C2 first attempt | about 0.45 hours |
| C2 rerun (estimate) | about 6 hours |
| **Total by the end of C2** | **about 18.5 hours of 30** |

Kaggle's own counter on the account settings page is the authority; these
figures are session lengths from the logs. The ablation and C3 are planned for
the next weekly quota. The command-line tool does not show when the quota
resets; the settings page does.

The free quota is 30 hours a week, so the core study fits in one week of quota
even with failures and re-runs. Spread over December to February, it leaves
plenty of slack. The earlier planning estimate (40 to 55 T4 hours, one GPU) is
close to the measured training time. Using both GPUs roughly halves the session
time.

## 5. Messages in the Kaggle log

- **"You are sending unauthenticated requests to the HF Hub. Please set a
  HF_TOKEN…"** This is harmless. At the start of each run, `timm` downloads the
  pretrained weights from Hugging Face without logging in. That only means
  lower download rate limits. A session downloads at most five weight files,
  far below any limit, and the files are the same with or without a token.
  Their SHA-256 values were recorded in smoke run S-K1
  (`results/v2/smoke/2026-12-09-kaggle-v1/weights_check.json`). No action
  needed. A token could be added as a Kaggle secret if downloads ever fail.
- **"Environment: Latest Container Image"** (Kaggle page). The kernel metadata
  on Kaggle names one fixed image by digest
  (`gcr.io/kaggle-private-byod/python@sha256:fc720c15…`), so the image does not
  change between versions. The run records confirm it: each records its
  library versions, and those are compared across the smoke run, the
  learning-rate check and the baselines.

## 6. If the supervisor asks

- **Why not the university GPUs?** Kaggle's free tier covers the study, and the
  same code also runs on any machine with a GPU, so moving would be easy if
  needed.
- **Why so fast?** The images are small (256 × 256, resized to 224), there are
  14,250 of them, and the models are small to medium (5 to 29 million
  parameters), all starting from ImageNet weights.
- **Is it reproducible?** Every run records the code commit, library versions,
  GPU, data hashes and its own timings. A run interrupted by a lost session
  resumes from its last epoch and reaches the same result.

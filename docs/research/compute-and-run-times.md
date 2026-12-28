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
Those times are for C0. The augmented conditions are slower because the
augmentation runs on the CPU: C1 runs took about 50 minutes and C2 runs about
100. The whole core study (79 runs, including the learning-rate check) needs
about 40 hours of Kaggle session time, against a free quota of 30 hours a
week, so it spans two weeks of quota.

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

- Session 21:56 on 10 December to about 08:08 on 11 December: **10.2 hours**
  (36,708 s) for **19.7 hours of training**.
- Per run 95 to 103 minutes, about three times C0 (27 to 35 minutes), with
  little difference between models. That uniformity is the sign of a CPU
  bottleneck: the GPU waits for the two loader workers, whatever the model.
- The 6-hour estimate was too low. It scaled the laptop's per-image CPU cost
  (18 ms) but the Kaggle CPU cores are slower and both lanes share them.
  Use about 10 hours for any future session of 12 C2-type runs.

### Robustness sessions (kernel `pdd-robustness`)

- Version 1 (C0 models), version 2 (C1 models) and version 3 (C2 models, 18 minutes) and version 4 (both ablation conditions, 17 minutes): about 20 minutes each, of
  which most is testing 12 checkpoints on 12 corruptions at 5 strengths.
- Version 5 (24 ablation models, 27 December): 31 minutes, after 77 minutes
  in Kaggle's queue.
- Version 6 (12 C3 models, 28 December): 19 minutes, after about 100
  minutes in the queue. Kaggle's queue times have grown since
  27 December (C3 version 11 also waited 1 hour 45 minutes).

### Ablation runs AB-1 (kernel version 7, 12 runs)

- Session 17:41 on 11 December to 01:54 on 12 December: **8.1 hours** for
  **15.1 hours of training**. A-BR runs 78 to 81 minutes, A-LR runs 69 to 73
  minutes (C2 runs, with both, took 95 to 103). Started with 6 h 22 m of quota
  left and crossed the weekly reset without stopping.

### Ablation extension (kernel version 8, 12 runs)

- ConvNeXt-Tiny and Swin-Tiny, A-BR and A-LR, pushed 15:33 on 15 December,
  queued until about 15:45. Session about 15:45 to 23:56 on 15 December:
  **8.2 hours** (29,422 s) for **15.4 hours of training**. A-BR runs 79 to 84
  minutes, A-LR runs 71 to 74 minutes, no resumes: the same pattern as
  version 7 (8.1 hours for ResNet50 and ViT-Small).
- The laptop's watcher stopped logging at 16:34 on 15 December (the laptop
  probably slept), so no pop-up came. The outputs were downloaded by hand on
  27 December.

### C3 smoke run (kernel version 9, 4 runs × 2 epochs)

- Session about 22:29 to 23:13 on 27 December: **0.74 hours**, of which about
  22 minutes are set-up (code download, PlantVillage, mask and background
  checks). Seconds per epoch: ConvNeXt-Tiny 316 to 324, Swin-Tiny 305 to 307,
  ViT-Small 299 to 300, ResNet50 295 to 296. That is 2 to 6% more than C2
  at the same seed. Peak GPU memory 1.4 to 3.3 GB.
- Projection for the 12 C3 runs: about 101 to 104 minutes per run, about
  10.2 hours per lane, **about 10.6 hours of session**. The entry script now
  starts a lane's next run only if it should end within 11 hours of the
  session start, so a slower session stops between runs instead of hitting
  Kaggle's 12-hour stop.

### C3 runs (kernel versions 10 and 11)

- Version 10: session about 23:27 on 27 December to 08:48 on 28 December,
  **9.35 hours**, of which about 28 minutes were set-up (the external sets
  are staged this time). Training per run 102 to 109 minutes (6,092 to
  6,524 s), slightly more than the smoke projection (101 to 104). Five runs
  finished on each lane. The sixth (ResNet50 and ViT-Small, seed 43) would
  have ended at about 11.2 hours, past the 11-hour budget, so both were
  skipped as designed; nothing was lost or half-run.
- Version 11 ran the two skipped runs, one per GPU. Pushed 12:21 on
  28 December, queued for about 1 hour 45 minutes, session about 14:06 to
  16:06: **2.0 hours** (7,199 s), with training 102 and 104 minutes.
- Lesson for 12-run C2-type sessions: at about 105 minutes per run, six runs
  per lane need about 11.2 hours with set-up, just over the budget. Plan 10
  runs per session (five per lane), or 12 only for the faster conditions.
- The watcher stopped logging from 04:13 to 12:17 (laptop asleep); the
  pop-up came at 12:18, 3.5 hours after the session ended.

### Stress test (kernel `pdd-stress-backgrounds`)

- Version 1, 11 December: 52 minutes for 36 models on 5,810 composites plus
  the original images.
- Version 2, 28 December: 36 minutes for 24 models (C2 and C3), after about
  70 minutes in the queue. Making the composites runs on the CPU, once per
  composite, shared by all models.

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
| C2 leaf-aware augmentation | 12 | 19.7 hours (measured) | 10.2 hours (measured) | Done |
| Component ablation (ResNet50, ViT-Small; one C2 augmentation each) | 12 | 15.1 hours (measured) | 8.1 hours (measured) | Done |
| Component ablation extension (ConvNeXt-Tiny, Swin-Tiny) | 12 | 15.4 hours (measured) | 8.2 hours (measured) | Done |
| C3 smoke run (4 models × 2 epochs, PlantVillage validation only) | 4 | 0.68 hours (measured) | 0.74 hours (measured) | Done |
| C3 feature-level methods (uses the C2 augmentation) | 12 | 21.0 hours (measured) | 9.35 hours (version 10, 10 runs) + 2.0 (version 11, 2 runs) | Done |
| Feature-level ablation, task 5.14 (DEC-016; 4 models) | 24 | about 40 hours | about 20 hours (two sessions) | After C3 |
| **Total** | **119** | **about 130 hours** | **about 69 hours** | |

### Weekly quota used (week of 7 December 2026)

| Session | Quota used |
| --- | --- |
| Smoke run, learning-rate check, C0, C1 | about 11.3 hours |
| Robustness versions 1 and 2 | about 0.7 hours |
| C2 first attempt | about 0.45 hours |
| C2 rerun | 10.2 hours (measured) |
| Robustness version 3 (C2 models, 11 December; queued about 10 minutes) | 0.3 hours (18 minutes, measured) |
| Stress test version 1 (36 models, 11 December; queued from 14:07) | 0.9 hours (52 minutes, measured) |
| **Total by the end of C2** | **about 24 hours of 30** (Kaggle's page: 23 h 37 m) |

The ablation (version 7) started at 17:41 on 11 December, 3 minutes inside the
remaining quota, and runs across the weekly reset. Kaggle charges session time,
not GPU time: two GPUs for one hour cost one hour, as the match between
Kaggle's figure and the summed session lengths shows.

The quota reset at about 00:00 on 12 December while version 7 was running; at
00:03 Kaggle showed 30 h of 30 available and the next reset in 167 h 47 m
(about 23:50 on Saturday 18 December). The session kept running across the
reset. Weekly reset: about midnight between Friday and Saturday, UK time.

### Weekly quota used (week from 12 December)

| Session | Quota used |
| --- | --- |
| Ablation version 7, part after the reset (00:00 to 01:54, 12 December) | about 1.9 hours |
| Ablation extension, version 8 (15 December) | 8.2 hours (measured) |

No project session ran in the week from 19 December (no new kernel
versions). Quota used outside this project is not visible from here.

### Weekly quota used (week from 26 December; reset about midnight 25/26 December)

| Session | Start (pushed) | End | Quota used |
| --- | --- | --- | --- |
| Robustness version 5 (24 ablation models) | 20:02 on 27 December; queued 77 minutes, ran about 21:19 | about 21:50 | 0.5 hours (31 minutes, measured) |
| C3 smoke run, training version 9 | 21:54 on 27 December; queued until about 22:29 | about 23:13 | 0.74 hours (2,653 s, measured) |
| C3, training version 10 (10 of 12 runs; 2 skipped by the time budget) | 23:21 on 27 December; queued until about 23:27 | about 08:48 on 28 December | 9.35 hours (33,667 s, measured) |
| C3, training version 11 (the 2 skipped runs) | 12:21 on 28 December; queued until about 14:06 | about 16:06 | 2.0 hours (7,199 s, measured) |
| Robustness version 6 (12 C3 models) | 16:47 on 28 December; queued until about 18:27 | about 18:46 | 0.3 hours (19 minutes, measured) |
| Stress test version 2 (C2 and C3, 24 models) | 18:49 on 28 December; queued until about 20:00 | about 20:36 | 0.6 hours (2,174 s, measured) |

Kaggle's own counter on the account settings page is the authority; these
figures are session lengths from the logs. The ablation and C3 are planned for
the next weekly quota. The command-line tool does not show when the quota
resets; the settings page does.

The free quota is 30 hours a week. C2 took longer than estimated (10.2 hours
against 6), so the core study needs two weeks of quota: C0 to C2 this week, the
ablation (about 8 hours) and C3 (about 10 hours) next week. That still leaves
slack before the January deliverable. Using both GPUs roughly halves the
session time.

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

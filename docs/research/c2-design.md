# C2 design: leaf masks, background replacement, leaf resizing

- **Status:** Implemented in code (2026-12-10). Background source chosen by the
  owner on 2026-12-10: option B, Wikimedia Commons public domain and CC0
  (`src/backgrounds.py`); 178 photos kept after screening and a
  visual review (123 train, 55 stress); `manifests/backgrounds/v1/`. C2 launched on
  2026-12-10 (training kernel version 5). Task 5.01 for the C2 methods; the C3 methods
  get their own note.
- **Sources:** Gui et al. (2021), full text and released code
  (FPDR commit `58e393c`: `dataload/background_mixing.py`,
  `dataload/random_crop.py`, `dataload/base_aug.py`); protocol section 8.

## 1. Leaf masks (`src/leaf_masks.py`, tasks 5.02 and 5.03)

| Step | This study | Paper / released code |
| --- | --- | --- |
| Source | The authors' segmented PlantVillage images (`raw/segmented`, pinned commit `7f7ecc7`), background set to black | Same images |
| Foreground | Brightest channel > 25 | HSV value > 23 |
| Clean-up | Opening (radius 2), largest connected component, **interior holes filled** | Erode and dilate once |
| Lesions | Kept, because holes are filled | Dark lesions can fall below the threshold and be replaced by background |
| Check | Grey-level correlation with our colour image ≥ 0.5 inside the leaf, and no better match at a 3-pixel shift | None |

The segmented images are colour-enhanced by their authors, so their pixels
differ from the colour images even where the leaf lines up exactly (mean
absolute difference 15 to 23 on a trial). Correlation and a shift test check
alignment without depending on colour. On a 300-image trial, all 300 passed.

Masks are data: built once, uploaded to Kaggle as a private dataset, verified
by SHA-256 from `masks.csv`. Only the colour image's pixels are used for
training, so models never see the colour-enhanced segmented images.

## 2. The two augmentations (`src/leaf_aug.py`, tasks 5.06 and 5.07)

Applied to training images only, before the C1 augmentation.

**Background replacement** (`BackgroundReplace`)

- Probability 0.3 per image, as in the released code.
- A random background photo; a random square crop of 50% to 100% of its
  shorter side, randomly mirrored, resized to the image.
- The colour image's leaf is pasted through its mask, with the mask edge
  blurred by 1 pixel.
- Difference from the paper: the paper pastes onto the *segmented* image with
  its own mask; this study uses the original colour image and the filled mask
  (protocol section 8).

**Leaf resizing** (`LeafResize`)

- Probability 0.75 per image (released `RandomCropping`).
- Scale 0.5 to 2.0 (paper), placed at a random position on a 448 × 448 canvas.
- A random square box of 0.3 to 1.0 of the canvas side is cut out and resized
  back; the box must hold at least half of the leaf (10 tries, otherwise the
  tight box around the leaf).
- Difference from the paper: the canvas is filled with the image's own
  border colour, not black, so leaf resizing adds no new background. The
  ablation can then separate the two augmentations. The released code uses
  `RandomResizedCrop(scale=(0.5, 1.0))` instead; this study follows the paper.

**Order inside C2:** background replacement, then leaf resizing, then the C1
pipeline (crop, flips, rotation, greyscale, colour jitter, normalisation).

## 3. Background images (task 5.04): option B chosen

Rules: independent of every test set (PlantDoc, Field-PV, PlantWild) and of
PlantVillage; licence recorded; frozen with hashes; **training backgrounds and
the backgrounds of the stress test (task 5.21, tier A) are disjoint sets**, so
the stress test measures transfer to unseen backgrounds.

| Option | Pros | Cons |
| --- | --- | --- |
| **A. The owner photographs them** (about 60: soil, compost, mulch, grass, mixed foliage, bark, wood, stone, concrete, fabric), indoors and outdoors | Owned outright (no licence question), certainly independent of the test sets, real phone-camera photos, quick (about an hour), links to tier B | Needs the owner |
| B. Wikimedia Commons, public domain or CC0 only | No owner time | Curation time; some photos may also appear in web-scraped test sets, so they must be screened by hash and dHash against PlantDoc and Field-PV |
| C. A texture dataset (for example DTD) | Large, ready | Research-only terms; textures rather than scenes |
| D. The 9 FPDR backgrounds | As the paper | No licence; same authors as Field-PV; only 9 |

The original recommendation was A (40 training and 20 stress-test photos). The
owner chose **B** on 10 December 2026.

### What was collected (backgrounds v1, executed 2026-12-10)

| Step | Result |
| --- | --- |
| Download | 335 public-domain and CC0 photos from Wikimedia Commons, in two batches: a first batch of bark, stone, wood, sand, concrete, soil, gravel, compost, mulch, grass, hedge and lawn photos, and a second, greener batch of clover (*Trifolium repens*), ivy (*Hedera helix*), moss and leaf textures so that similar-colour backgrounds are represented |
| Screening against the test sets | Exact hash and perceptual hash (dHash) compared with PlantVillage, PlantDoc and Field-PV: no match |
| Visual review (contact sheets) | Removed photos showing people, vehicles, buildings or sky, old prints and scans, and photos where a single object fills the frame |
| Kept | 178 photos: 123 for training and 55 held back for the similar-colour stress test (task 5.21); 34 of the 178 are mostly green |
| Frozen | Title, author, licence, source page and SHA-256 of each photo in `manifests/backgrounds/v1/manifest.csv` |
| Uploaded | Private Kaggle dataset `williamkyaww/pdd-backgrounds-v1`; training reads only the `train` rows |

The split into training and stress photos was made by photo before any C2
model was trained, and no external test result was used to choose photos.

## 4. Conditions and runs

| Condition | Training transform | Runs |
| --- | --- | --- |
| C2 | C1 + background replacement + leaf resizing | 12 (4 models × 3 seeds) |
| A-BR | C1 + background replacement only | 6 (ResNet50, ViT-Small × 3 seeds) |
| A-LR | C1 + leaf resizing only | 6 |

Learning rates and everything else as C0 and C1. Kaggle sessions need two
extra private datasets: the masks (`PDD_MASK_ROOT`) and the backgrounds
(`PDD_BACKGROUND_ROOT`).

## 5. Similar-colour stress test (task 5.21; implemented 2026-12-11)

Question: does accuracy fall when the background colour is close to the leaf
colour, and does C2 training change that? Code: `src/stress_backgrounds.py`;
kernel `williamkyaww/pdd-stress-backgrounds`.

| Item | Rule (fixed before any model was scored) |
| --- | --- |
| Images | The robustness sample: PlantVillage v2 test, 40 per class, seed 0 (584 images), less those without a mask that passed the checks (3 on Kaggle, leaving 581 and 5,810 composites) |
| Backgrounds | The 55 held-out `stress` photographs; none used in training |
| Composites | Each image on 10 backgrounds, a shuffled cycle with seed 0 (each background used about 106 times). Placement as `BackgroundReplace`, seeded by image and background, so all models see identical pixels |
| Colour distance | CIE76 Delta E in CIELAB between the mean leaf colour and the mean background colour of each composite |
| Groups | similar < 20, medium 20 to 40, distinct ≥ 40 |
| Models | The 12 core runs of each of C0, C1 and C2 (checkpoints from `pdd-c{0,1,2}-checkpoints`, hashes checked) |
| Reported | Accuracy and macro-F1 per group, seed means, against the same images on their original background |

The cut-offs were set from the distance distribution alone (no model output):
5th, 25th, 50th, 75th and 95th percentiles 12.3, 21.4, 27.7, 35.0 and 50.6,
giving 1,169 similar, 3,796 medium and 875 distinct composites. (The laptop copy of the masks also held the 3 failed masks, so that check used 584 images; the Kaggle run used 581. The cut-offs are unaffected.) For reference,
the original PlantVillage backgrounds have a median distance of 33.0 from
their leaves. Groups differ in their class mix (green healthy leaves fall
more often in "similar"); the class counts per group are saved with the
results and must be read alongside accuracy.

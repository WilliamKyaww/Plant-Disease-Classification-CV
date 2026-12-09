# Dataset Register

## Document status

- **Last updated:** 2026-11-12
- **Roles:** accepted in principle (DEC-006). Items marked *unverified* must be
  checked before the dataset is used.

Only PlantVillage is on disk. Everything about the other datasets comes from
their papers, repositories and dataset pages; nothing has been downloaded.
"Checked" below means the file listing, paper or page was read directly;
"reported" means it was taken from an abstract, a search result or a summarising
tool and still needs confirming.

## Summary

| Dataset | Role | Our classes | Images for our classes | Licence | Collection |
| --- | --- | --- | --- | --- | --- |
| PlantVillage | Source (train, validation, in-distribution test) | 15 of 15 | 20,638 (20,462 in split v2) | CC BY-SA 3.0 (upstream dataset card) | Single leaves on plain backgrounds, controlled conditions |
| PlantDoc (classification release) | External test A | 12 of 15 | 1,098 listed; 1,021 scored after exclusions | CC BY 4.0 | Web images (Google Images, Ecosia), whole images |
| Field-PV | External test B | 15 of 15 | 227 (no exclusions) | None stated | Web images (Google, Bing), cropped to one leaf |
| PLD | Potato field test | 3 | 4,062 reported; per-class counts unverified | *Unverified* | Reported: captured in Central Punjab, Pakistan |
| Shabrina et al. potato | Potato field test | 2 | 548 | CC BY 4.0 | Smartphones on farms, Central Java, Indonesia, August 2023 |
| PlantWild v1 | Optional field-training pool | 13 of 15 | *Unverified* | CC BY-NC-ND 4.0 | Web images (Google, Ecosia, Baidu) |

## PlantVillage

- **Local copy:** Kaggle `emmarex/plantdisease`, downloaded about 24 February
  2026: 20,638 images, 15 class folders, all 256×256. One further file without
  an image extension sits in the Yellow Leaf Curl Virus folder and is ignored.
- **Upstream:** <https://github.com/spMohanty/PlantVillage-Dataset> (`raw/color`,
  `raw/grayscale`, `raw/segmented`, `leaf-map.json`). Three sampled local files
  are byte-identical to `raw/color` (checked).
- **Licence:** the GitHub repository has no licence file; its Hugging Face
  dataset card declares `cc-by-sa-3.0` (checked).
- **Segmented variant:** upstream provides a background-removed copy of every
  image (`<name>_final_masked.jpg`), produced by an automated script (Mohanty et
  al., 2016). It is the intended source of leaf masks; not yet downloaded.
- **Known issues (checked locally):** several photographs per leaf; 14
  byte-identical pairs; two healthy leaves filed under late blight; a handful of
  web-style images among the healthy classes; each class drawn from one to three
  capture campaigns.
- **Citation:** Mohanty, Hughes and Salathé (2016); Hughes and Salathé (2015).

## PlantDoc

- **Release:** <https://github.com/pratikkayal/PlantDoc-Dataset>, pinned at
  commit `5467f6012d78d1c446145d5f582da6096f852ae8` (2021-05-02, the latest).
- **Contents (file listing counted):** 2,578 images in 28 class folders, 2,342
  under `train/` and 236 under `test/`; about 1 GB.
- **What it is:** the README calls it "Cropped-PlantDoc", but it holds the
  paper's uncropped images, not its 9,216 leaf crops. Confirmed by viewing a
  seeded sample of 24 (2026-11-12): whole plants, several leaves per image,
  collages and stock-photo watermarks. Image widths range from 115 to 6,000
  pixels.
- **Paper (read in full):** images were downloaded from Google Images and Ecosia
  using the 38 PlantVillage class names, filtered by four people against APSNet
  guidance, each image checked by two; classes with fewer than 50 images were
  dropped. The authors state that some images may be wrongly labelled.
- **Duplicates (manifest v1, 2026-11-12):** within our 13 classes, 48 groups of
  identical or near-identical images; 41 of them were found only by dHash
  (resized copies). All 41 were checked by eye and each is one photograph. The
  same photograph often carries two labels, for example potato early blight and
  tomato early blight. 56 copies with conflicting labels and 21 further
  same-label copies are excluded, leaving **1,023 of 1,100 images**.
- **Included images per class:** pepper healthy 61, pepper bacterial spot 67,
  potato early blight 102, potato late blight 93, tomato healthy 63, tomato
  bacterial spot 105, tomato early blight 77, tomato late blight 100, leaf mold
  90, Septoria leaf spot 138, spider mites 2, yellow leaf curl virus 72, mosaic
  virus 53. With a minimum support of 5, 12 classes and 1,021 images are scored.
- **No image matches PlantVillage** (SHA-256 or dHash within 2 bits).
- **Use here:** `train/` and `test/` are pooled into one evaluation set, because
  nothing is trained on PlantDoc in the core study.
- **Manifest:** `manifests/external/plantdoc/v1/`.
- **Detection release:** a separate repository holds bounding boxes for the same
  images; cropping leaves from them is a possible second evaluation view.

## Field-PV

- **Release:** inside <https://github.com/PatrickGui/FPDR> under
  `data/Field-PlantVillage/`, pinned at commit
  `58e393c685ad065e7109c7685b0c05d488abfc6d` (2021-10-25, the latest): 665
  images in 38 class folders. The same repository holds the synthetic
  `Syn-PlantVillage` set, which is not field data.
- **Paper (read in full):** images come from Google Image Search and Bing Image
  Search for the 38 PlantVillage categories, cropped so that each contains one
  leaf; at least 8 per category; used only as a test set.
- **Licence:** the repository has no licence file. Use is limited to evaluation;
  images are not redistributed.
- **Use here:** the 15 folders for our classes, 227 images (8 to 37 per class).
- **Manifest v1 (2026-11-12):** all 227 decode; none is duplicated within the set
  and none matches PlantVillage. `manifests/external/field_pv/v1/`.
- **Overlap with PlantDoc:** 23 of the 227 are the same photograph as a PlantDoc
  image (checked by eye). In 6 the two datasets give different labels. In one,
  Field-PV's Target Spot image carries the printed caption "Septoria Leaf
  Spot", so Field-PV's labels are not error-free either. Handling: DEC-014
  (accepted); full list in `docs/research/external-test-sets.md`.

## PLD (Potato Leaf Dataset)

- **Source:** Rashid et al. (2021), *Electronics* 10(17):2064 (reported; the
  article page could not be opened).
- **Reported:** 4,062 images of early blight, late blight and healthy potato
  leaves from Central Punjab, Pakistan, cropped and labelled with plant
  pathologists.
- ***Unverified:*** hosting, licence, per-class counts, capture conditions,
  whether leaves were photographed in place or detached.

## Shabrina et al. potato dataset

- **Release:** Mendeley Data, DOI 10.17632/ptz377bwb8.1, CC BY 4.0 (checked).
- **Article:** *Data in Brief* 52:109955 (2024) (read through a summarising
  tool).
- **Contents:** 3,076 images, 1500×1500: bacteria 569, fungi 748, healthy 201,
  nematode 68, pest 611, phytophthora 347, virus 532.
- **Use here:** healthy and phytophthora only (548 images). "Fungi" is a broad
  category and is not early blight.

## PlantWild v1

- **Release:** <https://huggingface.co/datasets/uqtwei2/PlantWild>, 4.35 GB,
  CC BY-NC-ND 4.0 (checked). Paper: Wei et al. (2024), ACM Multimedia.
- **Reported:** 18,542 images, 89 classes, collected from Google Images, Ecosia
  and Baidu; no de-duplication against PlantDoc or PlantVillage is described.
- **Our classes (from the published prompt file, checked):** 13, listed below.
  Per-class counts are *unverified*.
- **Use here:** only as a training pool for the optional added-field-data
  experiment, after removing anything that duplicates a test image. The licence
  forbids commercial use and derivatives: research only.

## Class mapping

"Exact" means the external class was built from the same PlantVillage class name.
It does not mean every label is correct.

| # | PlantVillage class | PlantDoc folder (images) | Field-PV folder (images) | PlantWild v1 class | Potato field sets |
| --- | --- | --- | --- | --- | --- |
| 0 | Pepper - Healthy | `Bell_pepper leaf` (61), exact | `20Pepper,_bell___healthy` (9) | `bell pepper leaf` | |
| 1 | Pepper - Bacterial Spot | `Bell_pepper leaf spot` (71), exact by construction; "leaf spot" is broader than bacterial spot | `19Pepper,_bell___Bacterial_spot` (13) | `bell pepper leaf spot`, conditional | |
| 2 | Potato - Healthy | none | `22Potato___healthy` (10) | `potato leaf` | PLD healthy; Shabrina healthy (201) |
| 3 | Potato - Early Blight | `Potato leaf early blight` (117) | `21Potato___Early_blight` (11) | `potato early blight` | PLD early blight |
| 4 | Potato - Late Blight | `Potato leaf late blight` (105) | `23Potato___Late_blight` (15) | `potato late blight` | PLD late blight; Shabrina phytophthora (347), conditional |
| 5 | Tomato - Healthy | `Tomato leaf` (63) | `31Tomato___healthy` (11) | `tomato leaf` | |
| 6 | Tomato - Bacterial Spot | `Tomato leaf bacterial spot` (110) | `29Tomato___Bacterial_spot` (10) | `tomato bacterial leaf spot` | |
| 7 | Tomato - Early Blight | `Tomato Early blight leaf` (88) | `30Tomato__Early_blight` (19) | `tomato early blight` | |
| 8 | Tomato - Late Blight | `Tomato leaf late blight` (111) | `32Tomato__Late__Blight` (28) | `tomato late blight` | |
| 9 | Tomato - Leaf Mold | `Tomato mold leaf` (91) | `33Tomato___Leaf_Mold` (17) | `tomato leaf mold` | |
| 10 | Tomato - Septoria Leaf Spot | `Tomato Septoria leaf spot` (151) | `34Tomato___Septoria_leaf_spot` (17) | `tomato septoria leaf spot` | |
| 11 | Tomato - Spider Mites | `Tomato two spotted spider mites leaf` (2), unsupported | `35Tomato_Spider_mites Two-spotted_spider_mite` (11) | none | |
| 12 | Tomato - Target Spot | none | `36Tomato___Target_Spot` (11) | none | |
| 13 | Tomato - Yellow Leaf Curl Virus | `Tomato leaf yellow virus` (76) | `38Tomato___Tomato_Yellow_Leaf_Curl_Virus` (37) | `tomato yellow leaf curl virus` | |
| 14 | Tomato - Mosaic Virus | `Tomato leaf mosaic virus` (54) | `37Tomato___Tomato_mosaic_virus` (8) | `tomato mosaic virus` | |

PlantDoc's own figure labels its plain `<crop> leaf` classes as healthy.

## Deferred and rejected

| Dataset | Verdict | Reason |
| --- | --- | --- |
| CCMT (Ghana; tomato part) | Deferred | Healthy and septoria map exactly; "leaf blight" and "leaf curl" are ambiguous; counts per class unverified |
| Tomato-Village (India) | Deferred | Class list not verified; reported classes are mostly outside our 15 |
| FieldPlant (Cameroon) | Deferred | Authors' release and class list not verified; community mirrors disagree |
| Syn-PV | Rejected as field data | PlantVillage leaves pasted on synthetic backgrounds |
| PlantSeg | Rejected as an independent test | Built on PlantWild |
| Augmented or merged Kaggle copies of PlantVillage | Rejected | Not independent; provenance unclear |
| Apple, maize, grape datasets | Rejected | Outside the 15 classes |

## Open verification items

- [x] PlantDoc: whole images confirmed; duplicate exclusions applied; screened
      against PlantVillage and Field-PV (2026-11-12).
- [x] Field-PV: screened against PlantVillage and PlantDoc (2026-11-12).
- [x] Decide how to treat the 6 photographs labelled differently in PlantDoc and
      Field-PV (DEC-014, accepted 2026-12-09: not scored in either set).
- [ ] PLD: locate the authors' release, licence and counts.
- [ ] Shabrina: confirm that "phytophthora" is late blight with the article text.
- [ ] PlantWild: per-class counts; de-duplication against all test sets.
- [ ] A camera-captured tomato or pepper field set with exact labels (none found
      so far).

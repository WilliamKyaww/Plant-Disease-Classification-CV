# External test sets: PlantDoc, Field-PV and the photographs they share

- **Written:** 2026-12-09
- **Decision recorded in:** `DECISIONS.md`, DEC-014 (accepted 2026-12-09)
- **Data behind every number:** `manifests/external/plantdoc/v1/images.csv`
  (column `also_in`) and `manifests/external/field_pv/v1/images.csv`

A copy of this note is kept outside the repository, in
`Documents/University/Dissertation/Agent Notes/Dataset Notes/`, for writing the report.

## 1. Why there are two external test sets

Every model is trained only on PlantVillage: photographs of single leaves taken
on plain backgrounds under controlled light. A PlantVillage test score shows how
well a model handles more images of the same kind. It does not show whether the
model works on photographs taken elsewhere. To measure that, each trained model
is also tested on two image collections from other sources. These are the
"external test sets". Nothing is ever trained or tuned on them.

Two sets are used instead of one because each has weaknesses, and a result that
holds on both is more convincing than a result on either alone.

| | PlantDoc (external test A) | Field-PV (external test B) |
| --- | --- | --- |
| Published in | Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection*, CoDS-COMAD 2020 | Gui et al. (2021), *Towards automatic field plant disease recognition*, Computers and Electronics in Agriculture 191, 106523 (the project's primary paper) |
| Where we got it | GitHub `pratikkayal/PlantDoc-Dataset`, commit `5467f60` (2 May 2021, the latest) | GitHub `PatrickGui/FPDR`, folder `data/Field-PlantVillage`, commit `58e393c` (25 October 2021, the latest) |
| How its images were collected | Downloaded from Google Images and Ecosia using the PlantVillage class names, then filtered by hand | Downloaded from Google Image Search and Bing Image Search using the PlantVillage class names, then cropped to one leaf per image |
| What an image looks like | Whole images: whole plants, several leaves, collages, watermarks | One leaf per image, cropped |
| Classes that match our 15 | 13 (12 are scored; see section 6) | All 15 |
| Images we use | 1,023 (of 1,100 in our classes; 77 removed as duplicates) | 227 (all of them) |
| Images per class | 2 to 138 | 8 to 37 |
| Licence | No licence file on GitHub (a Hugging Face copy states CC BY 4.0) | No licence file |

Both sets are "field" images only in a loose sense: they are photographs found
on the web, many from agricultural extension websites, not pictures taken in a
farm trial. The report describes them as external web images.

Neither set is uploaded anywhere by this project. Each Kaggle session downloads
the images from the pinned commits and checks every file against the SHA-256
recorded in the frozen manifest.

## 2. Two sets built the same way can contain the same photographs

Both sets were made by typing the same class names into web image search
engines. Popular disease photographs appear high in every search engine's
results, so the two research groups downloaded some of the same photographs.

## 3. How the shared photographs were found

When each manifest was built (`src/external_manifest.py`, 12 November 2026),
two fingerprints were computed for every image:

1. **SHA-256** of the file. Two files with the same SHA-256 are byte-for-byte
   identical.
2. **dHash**, a 64-bit "difference hash" of the picture itself. The image is
   shrunk to 9×8 grey pixels and each bit records whether a pixel is brighter
   than its right-hand neighbour. Resizing or re-saving a photograph barely
   changes its dHash, so copies at different sizes can be found. Two images
   whose dHashes differ in at most 2 of the 64 bits were flagged as possible
   copies.

The PlantDoc manifest was built with the Field-PV manifest as a reference
(`--flag-against`). Every PlantDoc image was compared with every Field-PV image
on both fingerprints, and each match was written into the PlantDoc manifest's
`also_in` column.

The fingerprints only flag candidates. All 23 flagged pairs were then checked
by eye on contact sheets, showing each pair side by side. Every pair was
confirmed to be the same photograph.

**Result: 23 photographs appear in both sets.** That is 23 of Field-PV's 227
images (10%) and 23 of PlantDoc's 1,023. Of the 23:

- 3 are byte-identical files;
- 20 are the same photograph at a different size or compression. Their dHashes
  differ by 0 or 1 bits, and Field-PV's copy is usually the smaller one.

The same check found no image in either set that matches a PlantVillage image.
This matters more, because PlantVillage is the training data.

## 4. The 17 shared photographs with the same label

In 17 of the 23 pairs, both datasets give the photograph the same class.

| PlantDoc image | Field-PV image | Class in both | Match |
| --- | --- | --- | --- |
| `train/Bell_pepper leaf spot/BacterialSpot10.jpg` | `19Pepper,_bell___Bacterial_spot/14.jpg` | Pepper - Bacterial Spot | resized, 1 bit |
| `train/Bell_pepper leaf spot/GX3DYbwOynSj6HftBUajAw_m.jpg` | `19Pepper,_bell___Bacterial_spot/15.jpg` | Pepper - Bacterial Spot | resized, 0 bits |
| `train/Potato leaf early blight/potato_early-blight_03_zoom.jpg` | `21Potato___Early_blight/18.jpg` | Potato - Early Blight | byte-identical |
| `train/Potato leaf late blight/foliar_late_blight.jpg` | `23Potato___Late_blight/32_images (14).jpg` | Potato - Late Blight | resized, 0 bits |
| `train/Tomato Early blight leaf/1576389-early%20blight%20symptoms.jpg` | `30Tomato__Early_blight/1576389.jpg` | Tomato - Early Blight | resized, 0 bits |
| `train/Tomato Early blight leaf/Tomato-early-blight_1_1-12wmver.jpg` | `30Tomato__Early_blight/Tomato-early-blight_1_1-12wmver.jpg` | Tomato - Early Blight | byte-identical |
| `train/Tomato Septoria leaf spot/66e7583ebe11cf0bd06435e4167bd4fd.jpg` | `34Tomato___Septoria_leaf_spot/26-500x375.jpg` | Tomato - Septoria Leaf Spot | resized, 0 bits |
| `train/Tomato Septoria leaf spot/septoria_tomato.jpg` | `34Tomato___Septoria_leaf_spot/34.jpg` | Tomato - Septoria Leaf Spot | resized, 1 bit |
| `train/Tomato leaf late blight/Late_blight_on_tomato_leaf_%287871756748%29.jpg` | `32Tomato__Late__Blight/images (12).jpg` | Tomato - Late Blight | resized, 0 bits |
| `train/Tomato leaf late blight/TomatoBlight.JPG.jpg` | `32Tomato__Late__Blight/images (3).jpg` | Tomato - Late Blight | resized, 1 bit |
| `train/Tomato leaf late blight/late-blight-fungicides.jpg` | `32Tomato__Late__Blight/images (4).jpg` | Tomato - Late Blight | resized, 0 bits |
| `train/Tomato leaf late blight/late-blight-tomato-leaf.jpg` | `32Tomato__Late__Blight/images (6).jpg` | Tomato - Late Blight | resized, 1 bit |
| `train/Tomato leaf late blight/late_blight_tomato_leaf5x12001.jpg` | `32Tomato__Late__Blight/images (2).jpg` | Tomato - Late Blight | resized, 0 bits |
| `train/Tomato mold leaf/leaf_mold2.jpg` | `33Tomato___Leaf_Mold/images (8).jpg` | Tomato - Leaf Mold | resized, 0 bits |
| `train/Tomato mold leaf/leaf_mold_nightshade1x500.jpg` | `33Tomato___Leaf_Mold/10.jpg` | Tomato - Leaf Mold | resized, 0 bits |
| `train/Tomato mold leaf/leaf_mold_tomato2x1200.jpg` | `33Tomato___Leaf_Mold/7.jpg` | Tomato - Leaf Mold | resized, 1 bit |
| `train/Tomato mold leaf/leaf_mold_tomato7x1200.jpg` | `33Tomato___Leaf_Mold/images (1).jpg` | Tomato - Leaf Mold | resized, 0 bits |

PlantDoc's `train/` and `test/` folders are its authors' own split. This project
trains nothing on PlantDoc, so both folders are pooled into one evaluation set.

## 5. The 6 shared photographs with different labels

In 6 of the 23 pairs, the two datasets give the same photograph different
classes. A photograph has one true condition, so at least one label in each
pair is wrong.

| PlantDoc image (label) | Field-PV image (label) | Match | Clue to which label is right |
| --- | --- | --- | --- |
| `test/Tomato Septoria leaf spot/6447731_orig.jpg` (Tomato - Septoria Leaf Spot) | `36Tomato___Target_Spot/images (1).jpeg` (Tomato - Target Spot) | resized, 0 bits | The photograph has the caption "Septoria Leaf Spot" printed on it, which points to the Field-PV label being wrong |
| `test/Tomato leaf bacterial spot/bact-spot-fig-1.jpg` (Tomato - Bacterial Spot) | `19Pepper,_bell___Bacterial_spot/6.jpg` (Pepper - Bacterial Spot) | byte-identical | Same disease, different crop; not resolved |
| `test/Tomato leaf bacterial spot/tomato_bacterial-speck_01_zoom.jpg` (Tomato - Bacterial Spot) | `34Tomato___Septoria_leaf_spot/31.jpg` (Tomato - Septoria Leaf Spot) | resized, 0 bits | The file name says "bacterial speck", a different bacterial disease, so possibly neither label fits; not resolved |
| `train/Potato leaf early blight/5688742112_147f33b89d_Phytophthora-Infestans.jpg` (Potato - Early Blight) | `23Potato___Late_blight/13.jpg` (Potato - Late Blight) | resized, 0 bits | The file name names *Phytophthora infestans*, the late-blight pathogen, which points to the PlantDoc label being wrong |
| `train/Tomato leaf bacterial spot/05-069f1.jpg` (Tomato - Bacterial Spot) | `34Tomato___Septoria_leaf_spot/30.jpg` (Tomato - Septoria Leaf Spot) | resized, 0 bits | Not resolved |
| `train/Tomato leaf bacterial spot/droppedImage_3.jpg` (Tomato - Bacterial Spot) | `36Tomato___Target_Spot/images (2).jpeg` (Tomato - Target Spot) | resized, 0 bits | Not resolved |

The clues are noted for the report. They are not used to correct any label:
neither the student nor the assistant is a plant pathologist, and correcting
test labels by judgement would let the person running the experiment shape the
test.

## 6. What the evaluation does with them

The rule was fixed on 2026-12-09, before any model had been scored on either
set, so it cannot have been tuned to the results.

**The 6 photographs with conflicting labels are left out of scoring in both
sets** (DEC-014). Scoring a model against a label known to be possibly wrong
would add noise. Keeping one set's label and dropping the other would mean
picking a side without evidence. This is the same rule already used inside
PlantDoc, where copies of one photograph filed under different classes are
removed. The images stay in the frozen manifests and the rule is applied when
the saved predictions are scored, so the manifests never change.

| Set | Before | After | Classes affected |
| --- | --- | --- | --- |
| Field-PV | 227 | 221 | Target Spot 11 → 9, Septoria Leaf Spot 17 → 15, Pepper Bacterial Spot 13 → 12, Potato Late Blight 15 → 14 |
| PlantDoc (12 scored classes) | 1,021 | 1,015 | Tomato Bacterial Spot 105 → 101, Septoria Leaf Spot 138 → 137, Potato Early Blight 102 → 101 |

**The 17 photographs with matching labels stay in both sets.** Each test set is
scored on its own, as the complete published set, so that results can be
compared with other papers that used it. A model never trains on either set,
so a shared photograph cannot leak information from training into testing.

The overlap matters in one place. When the report says "the result holds on
both external sets", the two sets are slightly less independent than two
unrelated collections would be, because 17 photographs count in both.
Therefore every external result is also reported with all 23 shared
photographs removed from both sets, as a sensitivity check. If a conclusion
changes when they are removed, the report says so.

**Minimum class size.** A class is scored on an external set only if that set
has at least 5 images of it (agreed 2026-12-09; protocol section 4). A
class with fewer images cannot give a meaningful F1 score, and macro-F1 would
give it the same weight as a class with 100 images. With 5 as the minimum,
PlantDoc's Tomato Spider Mites class (2 images) is not scored, so PlantDoc is
scored on 12 classes. All 15 Field-PV classes are scored, the smallest being
Tomato Mosaic Virus with 8.

## 7. Points for the report

- Web-sourced test sets overlap with each other. PlantDoc and Field-PV share
  10% of Field-PV's images (23 of 227), and in 6 of those 23 the two datasets
  disagree on the label.
- Both sets contain label errors. PlantDoc's authors say so themselves, and the
  printed "Septoria Leaf Spot" caption on an image Field-PV files as Target Spot
  shows Field-PV has them too. External scores therefore have a ceiling below
  100%, and small differences between models should not be over-read.
- Neither of the two papers read in full (Singh et al., 2020; Gui et al., 2021)
  describes screening its test images against the other set or against
  PlantVillage. Whether later papers that use these sets did so is still to be
  checked during the literature review. The screening belongs in the data
  chapter of the January deliverable.
- Field-PV has 8 to 37 images per class, so its per-class figures have wide
  intervals. The bootstrap intervals in protocol section 9 make that visible.

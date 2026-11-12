# Singh et al. (2020): PlantDoc: A Dataset for Visual Plant Disease Detection

| | |
| --- | --- |
| **Authors** | Davinder Singh, Naman Jain, Pranjali Jain, Pratik Kayal, Sudhakar Kumawat, Nipun Batra (IIT Gandhinagar) |
| **Venue** | CoDS COMAD 2020, 5 to 7 January 2020, Hyderabad, India. Peer-reviewed conference paper |
| **DOI** | <https://doi.org/10.1145/3371158.3371196>; preprint arXiv:1911.10317 |
| **Data** | Classification: <https://github.com/pratikkayal/PlantDoc-Dataset> (CC BY 4.0). Detection: <https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset> |
| **BibTeX key** | `singh2020plantdoc` |
| **Depth of reading** | Preprint read in full (5 pages, 2026-11-11). Classification repository file listing counted; no image viewed |
| **Role in this project** | External test A |
| **Recommendation** | Use as a test set, with the exclusions and cautions below |

## What the authors propose

A dataset of plant disease images taken outside the laboratory, with image-level
labels and leaf bounding boxes, and benchmarks showing that models trained on
PlantVillage perform poorly on it.

## Data

- About 20,900 images downloaded from Google Images and Ecosia using the
  scientific and common names of the 38 PlantVillage classes.
- Four people filtered them using image metadata and APSNet guidance; each image
  was checked by two; inappropriate, laboratory and duplicate images were
  removed; classes with fewer than 50 images were dropped.
- Final set: 2,598 images, 13 species, 27 classes (17 diseased, 10 healthy).
- Boxes were drawn around every leaf with LabelImg (a leaf wholly inside the
  box; box at least about one eighth of the image).
- **Cropped-PlantDoc (C-PD):** leaves cut out with the boxes, 9,216 images,
  described as low quality and small.

## Evaluation setting

Keras, images resized to 100×100, SGD. Table 1 uses the uncropped images with
VGG16; Table 2 uses C-PD with VGG16, InceptionV3 and InceptionResNetV2. Splits
are 80/20; the PlantVillage-trained rows test on all of PlantDoc.

## Reported results

| Setting | Model | Accuracy | F1 |
| --- | --- | --- | --- |
| Uncropped; ImageNet weights; train PlantDoc (80), test PlantDoc (20) | VGG16 | 13.74 | 0.12 |
| Uncropped; ImageNet weights; train PlantVillage, test PlantDoc (100) | VGG16 | 15.08 | 0.15 |
| Uncropped; ImageNet + PlantVillage weights; train PlantDoc (80) | VGG16 | 29.73 | 0.28 |
| C-PD; train PlantVillage, test C-PD (100) | VGG16 | 19.73 | 0.18 |
| C-PD; train PlantVillage, test C-PD (100) | InceptionV3 | 30.78 | 0.28 |
| C-PD; train PlantVillage, test C-PD (100) | InceptionResNetV2 | 39.87 | 0.38 |
| C-PD; ImageNet + PlantVillage weights; train C-PD (80) | InceptionResNetV2 | 70.53 | 0.70 |

The abstract's "up to 31%" refers to the reduction in classification error from
fine-tuning on PlantDoc.

## Limitations stated by the authors

"Due to lack of extensive domain expertise, there are some images in the dataset
which can potentially be wrongly classified"; tomato bacterial spot and septoria
are named as hard to tell apart. Images may show leaves of several classes.

## Points to note (our reading)

1. **The public classification repository is the uncropped set.** Its README
   calls it Cropped-PlantDoc, but it holds 2,578 files (2,342 train, 236 test)
   averaging about 390 KB, not 9,216 crops. C-PD would have to be rebuilt from
   the detection boxes.
2. **Duplicates and label conflicts.** The file listing contains 12 groups of
   byte-identical files; 11 cross train and test; 9 carry two labels (for
   example the same image under potato early blight and potato late blight).
3. **Class coverage for this project:** 12 of our 15 classes, 1,098 images. No
   potato healthy, no tomato target spot; spider mites has 2 images.
4. **Published PlantVillage-to-PlantDoc figures are not comparable with ours:**
   27 classes, 100×100 inputs, older architectures.
5. **Internet images, not a farm trial.** Backgrounds, scale and image quality
   vary, but so does provenance; some images may be illustrations or
   close-ups from extension websites.

## Relevance and adaptation

Pool `train/` and `test/` into one evaluation set (nothing is trained on it in
the core study); apply the pre-declared duplicate rules; score on the 12
supported classes with the matched-label rules of `protocol.md`. The detection
boxes allow a second view (leaf crops) that would separate the effect of leaf
scale from other shifts.

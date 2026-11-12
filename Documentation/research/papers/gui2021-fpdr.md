# Gui et al. (2021): Towards automatic field plant disease recognition

| | |
| --- | --- |
| **Authors** | Penghui Gui, Wenjie Dang, Feiyu Zhu, Qijun Zhao (Sichuan University) |
| **Venue** | *Computers and Electronics in Agriculture* 191 (2021) 106523. Peer-reviewed journal article |
| **DOI** | <https://doi.org/10.1016/j.compag.2021.106523> |
| **Code and data** | <https://github.com/PatrickGui/FPDR> (no licence file; last pushed 2021-10-25) |
| **BibTeX key** | `gui2021fpdr` |
| **Depth of reading** | Full text read (all 10 pages, 2026-11-11). Released code read directly: `main.py`, `models_load.py`, `utils.py`, `dataload/*.py`. Nothing was run. |
| **Role in this project** | Primary paper: source of the four methods in objective 4 and of the Field-PV test set |
| **Recommendation** | Use, with the adaptations and cautions below |

## What the authors propose

A ResNet50 trained only on PlantVillage, improved for field images by two data
augmentations and two feature-learning additions:

1. **Background replacing (BR).** Take the leaf from PlantVillage's
   black-background "Segmented" image and paste it onto a background image. The
   leaf mask comes from an HSV threshold on the segmented image, followed by a
   morphological opening to remove small holes caused by dark lesions. Nine
   backgrounds: three soil-like, three plant-like, three dark. Applied with
   probability 0.3 (Section 2.4.1, Fig. 4, Section 3.1).
2. **Leaf resizing (LR).** Resize the segmented leaf image by 0.5 to 2.0 times,
   paste it on a 448×448 black canvas, crop a random box whose sides are 0.3 to
   1.0 of the input size, and resize to 224×224 (Section 2.4.2, Section 3.1).
3. **Channel orthogonal constraint (COC).** Reshape the last feature map
   (2048×7×7) into 2048 channel vectors, compute the 2048×2048 matrix of cosine
   similarities between channels, and take the largest off-diagonal value as a
   loss (Eq. 1, Fig. 6). Weight α = 0.1.
4. **Species classification task (SCT).** A second head on the pooled
   third-stage features (1024-d) predicts the plant species (14 species),
   trained jointly with the 38-class disease head (Section 2.6, Fig. 3).

Total loss: α·L_channel + L_species + L_disease, both classification losses with
label smoothing 0.1 (Eq. 2 and 3).

The species task is an auxiliary training objective. Nothing in the paper
classifies the crop first and the disease second.

## Data

- **PlantVillage:** 54,306 images, 38 classes. Only the Segmented version is
  used as training input. Split 80/20 with all images of a leaf on one side,
  following Mohanty et al. (Section 3.1).
- **Syn-PV:** the PlantVillage test leaves pasted on one uniform complex
  background not used in training. Test only. Synthetic, not field data.
- **Field-PV:** 665 images for the 38 classes, at least 8 per class, obtained
  from Google Image Search and Bing Image Search and cropped so that each image
  contains one leaf (Section 2.1). Test only.

## Evaluation setting

ImageNet-pretrained ResNet50; PyTorch; batch 32; 200 epochs; backbone frozen for
the first three epochs at learning rate 0.001, then Adam at 0.0001 with weight
decay 0.0004; dropout 0.5. The learning rate is cut by 10 "when the test set's
accuracy did not increase for three consecutive times". Overall accuracy is the
only metric. One run per configuration; no seeds or variances are reported.

## Reported results

Table 2 (trained on Segmented PlantVillage):

| Method | Syn-PV | Field-PV |
| --- | --- | --- |
| Mohanty et al. GoogLeNet (reimplemented) | 0.6112 | 0.3097 |
| Brahimi et al. Inception-v3 (reimplemented) | 0.6639 | 0.4045 |
| Too et al. DenseNet-121 (reimplemented) | 0.6881 | 0.4120 |
| Baseline ResNet-50 (basic augmentation) | 0.8782 | 0.4181 |
| Baseline + BR + LR + COC + SCT | 0.9850 | 0.7203 |

Table 4 (ablation; each component added alone to the baseline):

| LR | BR | SCT | COC | PlantVillage (Segmented) | Syn-PV | Field-PV |
| --- | --- | --- | --- | --- | --- | --- |
| | | | | 0.9972 | 0.8782 | 0.4181 |
| ✓ | | | | 0.9955 | 0.7683 | 0.5609 |
| | ✓ | | | 0.9968 | 0.9886 | 0.4662 |
| | | ✓ | | 0.9986 | 0.7783 | 0.4812 |
| | | | ✓ | 0.9979 | 0.8901 | 0.5008 |
| ✓ | ✓ | ✓ | ✓ | 0.9970 | 0.9850 | 0.7203 |

Other results: Table 5 gives Field-PV accuracy for four crop-box ranges (0.5310,
0.5610, 0.5474, 0.5323; best 0.3 to 1.0). Fig. 8 varies the number of
backgrounds (3, 6, 9) and the probability (0.1, 0.3, 0.5) on Syn-PV. Fig. 10
compares the species head on each of the four feature stages using Field-PV.
Table 3 lists per-class Field-PV accuracy.

### Our 15 classes, derived from Table 3

Counting correct images from the per-class accuracies: baseline 64 of 227
(28.2%), full method 158 of 227 (69.6%). These come from a 38-way classifier in
a single run and are a reference point only, not a target. Classes that stay at
or near zero even with the full method: Potato healthy (0 of 10), Tomato Target
Spot (0 of 11), Tomato Spider mites (1 of 11), Tomato mosaic virus (1 of 8),
Tomato healthy (3 of 11).

## Points to note (our reading, not the authors' claims)

1. **Choices were made on the test data.** The crop-box range was selected by
   Field-PV accuracy (Table 5: "best performance on Field-PV can be obtained by
   a ratio range of 0.3∼1.0. … We set the ratio range value as 0.3∼1.0 in the
   other experiments"), and the species-head stage was compared on Field-PV
   (Fig. 10). The learning-rate schedule follows "the test set's accuracy". The
   72.03% is therefore an optimistic estimate.
2. **No combination of the two augmentations alone is reported.** Table 4 has
   single components and the full method only.
3. **Each component alone helps on Field-PV, but not on Syn-PV:** leaf resizing
   and the species head each lower Syn-PV accuracy (0.8782 to 0.7683 and 0.7783).
4. **Single backbone, single run, accuracy only.** Field-PV has 8 to 48 images
   per class, so overall accuracy is dominated by the larger classes.
5. **Training on Segmented images** means the model never sees PlantVillage's
   own backgrounds; the baseline is not the usual colour-image baseline.
6. **Internal inconsistencies.** The abstract and Table 2 give the baseline as
   41.81%; the conclusion says "from 39.38% to 72.03%". Table 4 gives leaf
   resizing alone as 0.5609 and Table 5 as 0.5610.
7. **Field-PV is web imagery**, cropped to single leaves, not photographs taken
   by the authors in fields. It may overlap with PlantDoc, which also draws on
   Google Images.

## Paper against released code

| Aspect | Paper | Released code |
| --- | --- | --- |
| Orthogonal constraint | 2048×2048 cosine similarity between channels (Eq. 1, Fig. 6) | `models_load.py` normalises each channel map, then computes `bmm(transpose(w), w)`, a 49×49 matrix over spatial positions; the loss is its largest off-diagonal entry |
| Leaf resizing | Resize, paste on a 448 canvas, crop a box | `RandomResizedCrop(scale=(0.5, 1.0))`; the paste-and-crop class `RandomCropping` exists but is commented out |
| Model selection | Learning rate reduced on test accuracy | `main.py` keeps the checkpoint with the lowest training loss; the validation block is commented out |
| Weight decay | 0.0004 | 0.0001 |
| What the script trains | Full method | `Plant_train(200, …'_BS_B_noRCR.pth')` with background replacement and no resizing |
| Seed | Not stated | `SEED = 10`, single run |

The repository contains Field-PV and Syn-PV, background image folders
(`back_list_3`, `back_list_6`, `back_list_9`, contents not inspected) and one
file `log/2021-01-21/ResNet50/_noRCR.pth` whose contents were not inspected. It
has no licence and no requirements file.

## Relevance and adaptation

- **Background replacement and leaf resizing** address two measured properties
  of the data: PlantVillage backgrounds predict the class (Noyan, 2022), and
  field leaves vary in scale and position. Both are model-agnostic. Planned as
  condition C2, with masks from the upstream segmented images with interior
  holes filled, colour images as input, and backgrounds from a source
  independent of every test set.
- **Species head and orthogonal constraint** are planned on top of C2 (C3) and
  as optional single-component ablations. For transformers the feature matrix
  is patch tokens by embedding dimensions, and the features are signed, so the
  loss needs a stated definition before it is implemented.
- **Hyperparameters** (probability 0.3, nine backgrounds, crop range 0.3 to 1.0,
  α = 0.1, third-stage species head) are taken from the paper as fixed values.
  They are not re-tuned on any external test set.
- **Field-PV** is used as external test B on our 15 classes.

## Limitations and future work stated by the authors

Multiple leaves in one image; multiple diseases on one leaf; covariate shift
between training and test domains (Section 4).

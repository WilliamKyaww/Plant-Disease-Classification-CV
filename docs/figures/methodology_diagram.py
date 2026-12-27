"""
Draws the experiment methodology diagram (docs/figures/methodology_diagram.png
and .svg). Panel style follows the example the supervisor shared: titled boxes,
a key, blue for completed steps, orange for the next step, white for planned.

    python docs/figures/methodology_diagram.py
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

DONE, NEXT, PLAN = "#9dbdd0", "#f5c4a5", "#ffffff"
EDGE, TEXT = "#2f4f66", "#1b1b1b"
HERE = os.path.dirname(os.path.abspath(__file__))

fig, ax = plt.subplots(figsize=(20, 11.25), dpi=110)
ax.set_xlim(0, 200)
ax.set_ylim(0, 114)
ax.axis("off")


def panel(x, y, w, h, title):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fill=False, lw=2, ec=TEXT))
    ax.text(x + 2, y + h, f" {title} ", fontsize=14, fontweight="bold", va="center", ha="left",
            backgroundcolor="white", color=TEXT)


def box(x, y, w, h, text, colour=DONE, fs=10, round_=False, bold=False):
    style = "round,pad=0.4,rounding_size=2.2" if round_ else "square,pad=0.3"
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=style, fc=colour, ec=EDGE, lw=1.6))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=TEXT,
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=16, lw=1.6, color=TEXT))


# ---------------------------------------------------------------- key
panel(2, 90, 38, 19, "Key")
for i, (c, t) in enumerate([(DONE, "Done"), (NEXT, "Next / in progress"), (PLAN, "Planned")]):
    yy = 103.5 - i * 4.4
    ax.add_patch(FancyBboxPatch((5, yy - 1.4), 5, 2.8, boxstyle="square,pad=0", fc=c, ec=EDGE, lw=1.4))
    ax.text(12.5, yy, t, va="center", fontsize=12)
ax.text(5, 91.6, "Status on 27 December 2026", fontsize=9.5, style="italic")

# ---------------------------------------------------------------- 1 source data
panel(2, 43, 38, 43, "1. Source data")
box(4.5, 73, 33, 8, "PlantVillage: 15 classes\n(pepper, potato, tomato)\n20,638 lab photos", fs=10)
arrow(21, 72.3, 21, 68.7)
box(4.5, 59, 33, 9, "Leak found: 79% of old test images\nshared a leaf with training\n→ new leaf-grouped split v2", fs=9.5)
arrow(21, 58.3, 21, 55.7)
box(4.5, 46, 10, 9, "Train\n70%\n14,250", fs=9.5)
box(16, 46, 10, 9, "Validation\n15%\n3,101", fs=9.5)
box(27.5, 46, 10, 9, "Test\n15%\n3,111", fs=9.5)

# ---------------------------------------------------------------- 2 external test sets
panel(2, 3, 38, 36, "2. External test sets")
box(4.5, 25, 16, 9, "PlantDoc\n12 classes\n1,015 images", fs=10)
box(21.5, 25, 16, 9, "Field-PV\n15 classes\n221 images", fs=10)
box(4.5, 6, 33, 15, "Web photos, not lab photos\nChecked against PlantVillage and\neach other: 23 shared photos,\n"
                    "6 with conflicting labels left out\nClasses need at least 5 images\n"
                    "Never used for training or tuning", fs=9.2)

# ---------------------------------------------------------------- 3 models
panel(44, 62, 70, 47, "3. Models (pretrained, then fine-tuned)")
box(49, 96, 60, 7, "ImageNet-1k pretrained weights (timm library)\n→  new 15-class output layer  →  fine-tune all weights",
    fs=10, round_=True)
ax.text(61.5, 92, "CNNs", ha="center", fontsize=12, fontweight="bold")
ax.text(96.5, 92, "Vision Transformers", ha="center", fontsize=12, fontweight="bold")
box(47, 80, 29, 8, "ResNet50\n25.6 M parameters, classic", fs=10)
box(82, 80, 29, 8, "ViT-Small/16\n22.1 M parameters, standard", fs=10)
box(47, 69, 29, 8, "ConvNeXt-Tiny\n28.6 M parameters, modern", fs=10)
box(82, 69, 29, 8, "Swin-Tiny\n28.3 M, hierarchical", fs=10)
for yy in (84, 73):
    ax.annotate("", xy=(81.4, yy), xytext=(76.6, yy), arrowprops=dict(arrowstyle="<->", lw=1.2))
ax.text(79, 78.5, "size-\nmatched", ha="center", va="center", fontsize=8.5)
ax.text(79, 64.5, "Same training recipe and budget for all four models", ha="center", fontsize=9.5, style="italic")

# ---------------------------------------------------------------- 4 training conditions
panel(44, 3, 70, 55, "4. Training conditions (cumulative)")
rungs = [
    ("C3", "+ auxiliary crop-species head\n+ channel orthogonal constraint", NEXT),
    ("C2", "+ background replacement\n+ leaf resizing", DONE),
    ("C1", "+ colour and geometric augmentation", DONE),
    ("C0", "Plain fine-tuning, flips only (baseline)", DONE),
]
for i, (name, text, colour) in enumerate(rungs):
    yy = 43 - i * 9.5
    box(47, yy, 9, 6.5, name, colour, fs=13, bold=True)
    box(58, yy, 53, 6.5, text, colour, fs=10)
    if i < 3:
        arrow(51.5, yy - 2.7, 51.5, yy - 0.5)
ax.text(79, 9, "Same recipe for every model: AdamW, 20 epochs, warm-up + cosine schedule,\n"
               "class-weighted loss, learning rate chosen per model on validation loss,\n"
               "3 seeds (41, 42, 43): 48 runs + two 24-run ablations", ha="center", va="center", fontsize=9.3)

# ---------------------------------------------------------------- 5 evaluation
panel(118, 62, 80, 47, "5. Evaluation (outputs saved per image)")
box(121, 92, 35, 10, "PlantVillage test\n(same source)", DONE, fs=11)
box(160, 92, 35, 10, "PlantDoc and Field-PV\n(other sources)", DONE, fs=11)
box(121, 77, 74, 10, "Matched classes  ·  macro-F1 (main) and accuracy\n"
                     "per-class precision and recall  ·  confusion matrices\nmean ± SD over 3 seeds", DONE, fs=10)
arrow(138.5, 91.3, 138.5, 87.7)
arrow(177.5, 91.3, 177.5, 87.7)
box(121, 66, 74, 7.5, "Gap = PlantVillage score − external score\nwith 95% bootstrap intervals", DONE, fs=10.5,
    bold=True)
arrow(158, 76.3, 158, 74.2)

# ---------------------------------------------------------------- 6 analysis
panel(118, 3, 80, 55, "6. Analysis")
box(121, 41, 35.5, 11, "RQ1: how big is the gap?\nC0: macro-F1 0.99 on PlantVillage\n→ 0.17 to 0.33 on web images",
    DONE, fs=9.5)
box(159.5, 41, 35.5, 11, "RQ2: do transformers lose\nless than CNNs? C0: no family\ndifference; depends on the pair",
    DONE, fs=9.5)
box(121, 27, 35.5, 10, "RQ3: which training changes\nnarrow the gap? (C0 → C3)\nC1 small gains; C2 large gains", NEXT, fs=10)
box(159.5, 27, 35.5, 10, "RQ4: zero-shot vision-\nlanguage model (CLIP)", PLAN, fs=10)
box(121, 7, 74, 15, "Supporting analyses:\nbackground-mask accuracy vs hand-drawn masks  ·  similar-colour backgrounds\n"
                    "real-world simulation (lighting, blur, noise)  ·  phone-camera recapture\n"
                    "healthy-or-diseased reading  ·  calibration  ·  Grad-CAM  ·  speed and consistency",
    PLAN, fs=9.3)

# ---------------------------------------------------------------- flow between panels
arrow(40.3, 50, 43.7, 80)      # split -> models
arrow(40.3, 30, 43.7, 40)      # external sets -> trained models are tested on them
arrow(79, 58.3, 79, 61.7)      # conditions -> models
arrow(114.3, 85, 117.7, 97)    # models -> evaluation
arrow(158, 61.7, 158, 58.3)    # evaluation -> analysis

ax.text(100, 112.3, "Cross-dataset generalisation of CNNs and Vision Transformers for crop leaf disease classification",
        ha="center", fontsize=16, fontweight="bold")
fig.savefig(os.path.join(HERE, "methodology_diagram.png"), bbox_inches="tight", facecolor="white")
fig.savefig(os.path.join(HERE, "methodology_diagram.svg"), bbox_inches="tight", facecolor="white")
print("saved")

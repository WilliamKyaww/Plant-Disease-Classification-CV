"""
Robustness curves from a robustness_<condition>.json file (tier A).

One panel per corruption: macro-F1 (mean over seeds) against severity 0 (clean)
to 5, one line per model.

    python -m src.plot_robustness results/v2/robustness/c0/robustness_C0.json
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from src import corruptions
except ImportError:  # pragma: no cover
    from . import corruptions

LABELS = {"resnet50": "ResNet50 (CNN)", "convnext_tiny": "ConvNeXt-Tiny (CNN)",
          "vit_small": "ViT-Small (transformer)", "swin_tiny": "Swin-Tiny (transformer)"}
STYLE = {"resnet50": ("#1f77b4", "-"), "convnext_tiny": ("#1f77b4", "--"),
         "vit_small": ("#d62728", "-"), "swin_tiny": ("#d62728", "--")}
TITLES = {"darker": "Darker", "brighter": "Brighter", "low_contrast": "Low contrast",
          "colour_cast": "Colour cast", "shadow": "Shadow", "defocus_blur": "Out-of-focus blur",
          "motion_blur": "Motion blur", "sensor_noise": "Sensor noise", "jpeg": "JPEG compression",
          "low_resolution": "Low resolution", "zoom_out": "Leaf smaller in frame", "cut_off": "Leaf cut off"}


def plot(path: str) -> str:
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    summary = data["summary"]
    fig, axes = plt.subplots(3, 4, figsize=(16, 10.5), sharey=True)
    for ax, name in zip(axes.flat, corruptions.NAMES):
        for model in ("resnet50", "convnext_tiny", "vit_small", "swin_tiny"):
            if model not in summary:
                continue
            s = summary[model]["settings"]
            ys = [s["clean:0"]["macro_f1"]] + [s[f"{name}:{k}"]["macro_f1"] for k in corruptions.SEVERITIES]
            colour, line = STYLE[model]
            ax.plot(range(6), ys, line, color=colour, marker="o", ms=3.5, lw=1.8, label=LABELS[model])
        ax.set_title(TITLES[name], fontsize=12)
        ax.set_xticks(range(6))
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    for ax in axes[:, 0]:
        ax.set_ylabel("Macro-F1")
    for ax in axes[-1]:
        ax.set_xlabel("Severity (0 = clean)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=11, frameon=False)
    n = data["sample"]["images"]
    fig.suptitle(f"Simulated real-world conditions, condition {data['condition']}: PlantVillage test sample "
                 f"({n} images), mean of 3 seeds", fontsize=14)
    fig.tight_layout(rect=(0, 0.04, 1, 0.96))
    out = os.path.join(os.path.dirname(path), f"robustness_curves_{data['condition']}.png")
    fig.savefig(out, dpi=120, facecolor="white")
    return out


if __name__ == "__main__":
    print(plot(sys.argv[1]))

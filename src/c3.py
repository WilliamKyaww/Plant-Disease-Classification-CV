"""
C3: auxiliary species head and channel orthogonal constraint (tasks 5.08 and
5.09; protocol section 8; design in docs/research/c3-design.md version 2;
DEC-016).

Both are training-only additions to the C2 recipe:

- **Species head.** One linear layer (PyTorch's default initialisation, with
  bias, no dropout) reads the globally averaged raw output of the stage that
  ends at stride 16. For ViT-Small this is block 10 of 12, patch tokens only.
  It predicts the crop (pepper, potato, tomato). The loss is cross-entropy
  with inverse-frequency crop weights from the training split, at weight 1.0
  (Gui et al., Eq. 2).
- **Channel orthogonal constraint.** It reads the raw output of the last
  stage or block (patch tokens only for ViT-Small). For each image the
  features form a matrix of C channels by P positions. Channels whose
  Euclidean norm is 1e-6 or less are left out and the rest are scaled to
  unit length. The loss is the mean squared cosine over the m(m - 1) ordered
  pairs of distinct valid channels, the same as the mean over unordered
  pairs. An image with fewer than two valid channels contributes zero, and
  the batch loss is the mean over images. The weight is alpha = 0.1 (Gui et
  al., section 3.1), not tuned. It is computed in float32 outside mixed
  precision through the identity ||U U^T||_F^2 = ||U^T U||_F^2, so ResNet50
  needs a 49 x 49 matrix per image, not 2048 x 2048. The paper's own
  reduction, the largest off-diagonal |cosine|, is computed without gradient
  and logged. It is never trained on.

In evaluation mode a ``C3Model`` returns exactly the plain model's 15 disease
logits. The runner saves the plain disease model as the final checkpoint, so
every existing loader reads it unchanged. The species head is run on
PlantVillage validation only (``predict_species``).
"""
from __future__ import annotations

import copy
from collections import Counter
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import torch
import torch.nn as nn

try:
    from src import models_v2
    from src.utils import CROP_CLASSES, FOLDER_METADATA, NUM_CLASSES, NUM_CROPS
except ImportError:  # pragma: no cover - package-relative fallback
    from . import models_v2
    from .utils import CROP_CLASSES, FOLDER_METADATA, NUM_CLASSES, NUM_CROPS

SPEC_VERSION = "pdd-c3/v1"
SPECIES_WEIGHT = 1.0      # Gui et al., Eq. 2
COC_WEIGHT = 0.1          # Gui et al., section 3.1 (alpha)
NORM_THRESHOLD = 1e-6     # channels with Euclidean norm <= this are left out
CROPS = sorted(CROP_CLASSES, key=CROP_CLASSES.get)   # ["pepper", "potato", "tomato"]
SPECIES_EVAL_SETS = ("pv_val",)  # DEC-016: never PlantDoc or Field-PV


@dataclass(frozen=True)
class Layers:
    """Where the two additions read features (timm ``forward_intermediates`` indices)."""
    species_index: int
    coc_index: int
    species_layer: str
    coc_layer: str
    species_channels: int
    coc_channels: int


LAYERS = {
    "resnet50": Layers(3, 4, "layer3", "layer4", 1024, 2048),
    "convnext_tiny": Layers(2, 3, "stages.2", "stages.3", 384, 768),
    "swin_tiny": Layers(2, 3, "layers.2", "layers.3", 384, 768),
    "vit_small": Layers(9, 11, "blocks.9", "blocks.11", 384, 384),
}


def crop_of_class() -> list[int]:
    """Crop index (0 pepper, 1 potato, 2 tomato) of each of the 15 classes, in label order."""
    out = [None] * NUM_CLASSES
    for meta in FOLDER_METADATA.values():
        out[meta["class_label"]] = CROP_CLASSES[meta["crop"]]
    return out


def crop_weights(train_labels: list[int]) -> tuple[torch.Tensor, dict[str, int]]:
    """Inverse-frequency crop weights N / (K * n_k) from the training labels, and the counts."""
    crops = crop_of_class()
    counts = Counter(crops[label] for label in train_labels)
    n, present = len(train_labels), sum(1 for k in range(NUM_CROPS) if counts[k])
    weights = torch.tensor([n / (present * counts[k]) if counts[k] else 0.0 for k in range(NUM_CROPS)],
                           dtype=torch.float32)
    return weights, {CROPS[k]: counts[k] for k in range(NUM_CROPS)}


def spec(model: str) -> dict:
    """The full C3 specification for one model: stored in the run configuration, checked on resume."""
    name = models_v2.get_spec(model).name
    if name not in LAYERS:
        raise ValueError(f"C3 is defined for the four core models only, not '{name}'")
    layers = LAYERS[name]
    tokens = ", patch tokens only (class token excluded)" if name == "vit_small" else ""
    return {
        "version": SPEC_VERSION,
        "design": "docs/research/c3-design.md version 2; DEC-016",
        "species_head": {
            "layer": layers.species_layer, "timm_index": layers.species_index,
            "features": "raw output, intermediate norm off" + tokens + "; global mean over positions",
            "channels": layers.species_channels,
            "head": "Linear(channels, 3) with bias; PyTorch default initialisation after the seeded "
                    "base model; no dropout",
            "crops": list(CROPS), "crop_of_class": crop_of_class(),
            "loss": "cross-entropy with inverse-frequency crop weights N/(3 n_crop) from the training "
                    "split; weighted mean over the batch",
            "label_smoothing": 0.0, "weight": SPECIES_WEIGHT,
            "evaluated_on": list(SPECIES_EVAL_SETS),
        },
        "orthogonal_constraint": {
            "layer": layers.coc_layer, "timm_index": layers.coc_index,
            "features": "raw output, intermediate norm off" + tokens,
            "channels": layers.coc_channels,
            "compares": "channels (paper text, Eq. 1), not positions (released code)",
            "valid_channel": f"Euclidean norm > {NORM_THRESHOLD}", "threshold": NORM_THRESHOLD,
            "reduction": "per image: mean squared cosine over distinct valid channel pairs (0 if fewer "
                         "than 2 valid channels); batch: mean over images",
            "computation": "float32 outside autocast; ||U U^T||_F^2 = ||U^T U||_F^2 minus the squared "
                           "diagonal, divided by m(m-1)",
            "weight": COC_WEIGHT,
            "logged_not_trained": ["max_abs_cosine (paper's reduction)", "mean_abs_cosine",
                                   "valid_channels", "degenerate_images"],
        },
        "total_loss": f"L_disease + {SPECIES_WEIGHT} * L_species + {COC_WEIGHT} * L_orthogonal",
        "disease_loss": "unchanged from C0 to C2: inverse-frequency class-weighted cross-entropy",
        "evaluation": "disease head only; final checkpoint holds the plain 15-class model",
    }


# --------------------------------------------------------------------------- model

class C3Outputs(NamedTuple):
    disease: torch.Tensor        # B x 15 logits
    species: torch.Tensor        # B x 3 logits
    coc_features: torch.Tensor   # B x C x H x W, raw last-stage features


class C3Model(nn.Module):
    """A timm model with a species head; extra outputs in training mode only.

    ``backbone`` must provide timm's ``forward_intermediates`` and
    ``forward_head``. In evaluation mode ``forward`` is the backbone's own
    forward, so the logits are exactly those of the plain model.
    """

    def __init__(self, backbone: nn.Module, layers: Layers, num_crops: int = NUM_CROPS):
        super().__init__()
        self.backbone = backbone
        self.layers = layers
        self.species_head = nn.Linear(layers.species_channels, num_crops)

    def disease_model(self) -> nn.Module:
        """The plain 15-class model (backbone and disease head) that is saved and evaluated."""
        return self.backbone

    def forward(self, x: torch.Tensor):
        if not self.training:
            return self.backbone(x)
        return self.train_outputs(x)

    def train_outputs(self, x: torch.Tensor) -> C3Outputs:
        """One backbone pass giving disease logits, species logits and the constraint's features."""
        final, (species_map, coc_map) = self._intermediates(x)
        return C3Outputs(self.backbone.forward_head(final),
                         self.species_head(species_map.mean(dim=(2, 3))), coc_map)

    def _intermediates(self, x: torch.Tensor):
        final, inter = self.backbone.forward_intermediates(
            x, indices=[self.layers.species_index, self.layers.coc_index], norm=False,
            stop_early=False, output_fmt="NCHW", intermediates_only=False)
        if len(inter) != 2:
            raise RuntimeError(f"Expected 2 intermediate outputs, got {len(inter)}")
        species_map, coc_map = inter
        if species_map.shape[1] != self.layers.species_channels or coc_map.shape[1] != self.layers.coc_channels:
            raise RuntimeError(f"Unexpected feature shapes {tuple(species_map.shape)} and {tuple(coc_map.shape)}; "
                               f"expected {self.layers.species_channels} and {self.layers.coc_channels} channels")
        return final, (species_map, coc_map)

    @torch.no_grad()
    def species_logits(self, x: torch.Tensor) -> torch.Tensor:
        _, (species_map, _) = self._intermediates(x)
        return self.species_head(species_map.mean(dim=(2, 3)))


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> C3Model:
    """The registry model with its pinned weights, then the species head (built after, so the
    disease head is initialised exactly as in C0 to C2 for the same seed)."""
    spec(name)  # rejects models without a C3 definition
    backbone = models_v2.build_model(name, num_classes, pretrained=pretrained)
    return C3Model(backbone, LAYERS[models_v2.get_spec(name).name])


@torch.no_grad()
def forward_check(model: C3Model, image_size: int, device: torch.device, tolerance: float = 1e-4) -> float:
    """Largest difference between the training path's disease logits and the plain forward.

    Run once before training, in evaluation mode, in float32, on a fixed random
    input from a private generator (global random state is untouched).
    """
    was_training = model.training
    model.eval()
    x = torch.randn(2, 3, image_size, image_size, generator=torch.Generator().manual_seed(0)).to(device)
    diff = float((model.train_outputs(x).disease - model.backbone(x)).abs().max().item())
    model.train(was_training)
    if not diff <= tolerance:
        raise RuntimeError(f"C3 training path differs from the plain model (max |difference| {diff:.3g})")
    return diff


# --------------------------------------------------------------------------- orthogonal constraint

def _unit_channels(features: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor]:
    """B x C x P float32 rows scaled to unit length; rows with norm <= threshold set to zero."""
    f = features.flatten(2).float()
    sq = f.pow(2).sum(-1)
    valid = sq > threshold ** 2
    scale = torch.where(valid, sq.clamp_min(threshold ** 2).rsqrt(), torch.zeros_like(sq))
    return f * scale.unsqueeze(-1), valid


def coc_loss(features: torch.Tensor, threshold: float = NORM_THRESHOLD) -> tuple[torch.Tensor, dict]:
    """Mean squared off-diagonal channel cosine per image, then the mean over images.

    ``features``: B x C x H x W (or B x C x P). Returns the loss and, per image,
    the number of valid channels and whether the image was degenerate (fewer
    than two valid channels; it then contributes zero).
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        u, valid = _unit_channels(features, threshold)
        m = valid.sum(-1).to(torch.float32)
        gram = u @ u.transpose(1, 2) if u.shape[1] <= u.shape[2] else u.transpose(1, 2) @ u
        total = gram.pow(2).sum(dim=(1, 2))                  # every ordered pair, self-pairs included
        self_pairs = u.pow(2).sum(-1).pow(2).sum(-1)         # sum over channels of (u_i . u_i)^2
        pairs = m * (m - 1)
        ok = pairs > 0
        per_image = torch.where(ok, (total - self_pairs) / pairs.clamp_min(1.0), torch.zeros_like(total))
        return per_image.mean(), {"valid_channels": m.detach(), "degenerate": ~ok}


def coc_loss_direct(features: torch.Tensor, threshold: float = NORM_THRESHOLD) -> torch.Tensor:
    """The same loss from the full C x C cosine matrix (reference for tests; memory-hungry)."""
    u, valid = _unit_channels(features, threshold)
    sims = u @ u.transpose(1, 2)
    eye = torch.eye(sims.shape[1], dtype=torch.bool, device=sims.device)
    pair = valid.unsqueeze(2) & valid.unsqueeze(1) & ~eye
    count = pair.sum(dim=(1, 2)).to(sims.dtype)
    per_image = torch.where(count > 0, (sims.pow(2) * pair).sum(dim=(1, 2)) / count.clamp_min(1.0),
                            torch.zeros_like(count))
    return per_image.mean()


@torch.no_grad()
def coc_diagnostics(features: torch.Tensor, threshold: float = NORM_THRESHOLD, chunk: int = 8) -> dict:
    """Paper's reduction and companions, without gradient: per-batch sums for epoch means.

    For each image with at least two valid channels: the largest off-diagonal
    |cosine| (Gui et al., Eq. 1, with the absolute value for signed features)
    and the mean |cosine| over distinct valid pairs.
    """
    with torch.autocast(device_type=features.device.type, enabled=False):
        u, valid = _unit_channels(features.detach(), threshold)
        m = valid.sum(-1).to(torch.float32)
        ok = m >= 2
        max_abs = torch.zeros_like(m)
        mean_abs = torch.zeros_like(m)
        for i in range(0, u.shape[0], chunk):
            sims = (u[i:i + chunk] @ u[i:i + chunk].transpose(1, 2)).abs()
            sims.diagonal(dim1=1, dim2=2).zero_()
            max_abs[i:i + chunk] = sims.amax(dim=(1, 2))
            pairs = m[i:i + chunk] * (m[i:i + chunk] - 1)
            mean_abs[i:i + chunk] = sims.sum(dim=(1, 2)) / pairs.clamp_min(1.0)
        return {"max_abs_cosine": (max_abs * ok).sum(), "mean_abs_cosine": (mean_abs * ok).sum(),
                "scored_images": ok.sum(), "valid_channels": m.sum(), "degenerate_images": (~ok).sum(),
                "images": torch.tensor(u.shape[0], device=u.device)}


# --------------------------------------------------------------------------- objective

class C3Objective:
    """The C3 training loss on top of the unchanged disease loss, and its per-epoch record."""

    def __init__(self, train_labels: list[int], device: torch.device, species_weight: float = SPECIES_WEIGHT,
                 coc_weight: float = COC_WEIGHT, threshold: float = NORM_THRESHOLD):
        self.weights, self.counts = crop_weights(train_labels)
        self.crop_of_class = torch.tensor(crop_of_class(), dtype=torch.long, device=device)
        self.species_criterion = nn.CrossEntropyLoss(weight=self.weights.to(device))
        self.species_weight, self.coc_weight, self.threshold = species_weight, coc_weight, threshold
        self.reset()

    def describe(self) -> dict:
        return {"species": {"weight": self.species_weight, "crop_weights": [round(float(w), 6) for w in self.weights],
                            "train_crop_counts": self.counts},
                "orthogonal": {"weight": self.coc_weight, "threshold": self.threshold,
                               "reduction": "mean squared cosine over valid channel pairs, per image; batch mean"}}

    def terms(self, out: C3Outputs, y: torch.Tensor, disease_loss: torch.Tensor) -> dict[str, torch.Tensor]:
        """The three weighted terms, with gradient."""
        species = self.species_criterion(out.species.float(), self.crop_of_class[y])
        coc, info = coc_loss(out.coc_features, self.threshold)
        self._last = {"species": species, "coc": coc, "info": info}
        return {"disease": disease_loss, "species": self.species_weight * species, "coc": self.coc_weight * coc}

    def __call__(self, out: C3Outputs, y: torch.Tensor, disease_loss: torch.Tensor) -> torch.Tensor:
        terms = self.terms(out, y, disease_loss)
        total = terms["disease"] + terms["species"] + terms["coc"]
        self._accumulate(out, y, disease_loss, total)
        return total

    # Per-epoch sums are kept on the device and read once per epoch.
    def reset(self) -> None:
        self._sums: dict[str, torch.Tensor] = {}
        self._seen = 0

    def _add(self, key: str, value: torch.Tensor) -> None:
        value = value.detach().float()
        self._sums[key] = self._sums[key] + value if key in self._sums else value

    def _accumulate(self, out, y, disease_loss, total) -> None:
        n = y.size(0)
        self._seen += n
        self._add("disease", disease_loss * n)
        self._add("species", self._last["species"] * n)
        self._add("coc", self._last["coc"] * n)
        self._add("total", total * n)
        self._add("species_correct", (out.species.argmax(1) == self.crop_of_class[y]).sum())
        for key, value in coc_diagnostics(out.coc_features, self.threshold).items():
            self._add("diag_" + key, value)

    def epoch_stats(self) -> dict:
        """Means over the epoch's training batches (call once per epoch, then ``reset``)."""
        s = {k: float(v.item()) for k, v in self._sums.items()}
        n = max(1, self._seen)
        scored = max(1.0, s.get("diag_scored_images", 0.0))
        return {
            "train_disease_loss": s.get("disease", 0.0) / n,
            "train_species_loss": s.get("species", 0.0) / n,
            "train_coc_loss": s.get("coc", 0.0) / n,
            "train_total_loss": s.get("total", 0.0) / n,
            "train_species_acc": s.get("species_correct", 0.0) / n,
            "coc_max_abs_cosine": s.get("diag_max_abs_cosine", 0.0) / scored,
            "coc_mean_abs_cosine": s.get("diag_mean_abs_cosine", 0.0) / scored,
            "coc_valid_channels": s.get("diag_valid_channels", 0.0) / max(1.0, s.get("diag_images", 0.0)),
            "coc_degenerate_images": int(s.get("diag_degenerate_images", 0.0)),
        }


def gradient_norms(model: C3Model, objective: C3Objective, criterion: nn.Module, images: torch.Tensor,
                   y: torch.Tensor) -> dict:
    """Norm of each weighted term's gradient on the shared backbone parameters, on one batch.

    A smoke-run check that each term reaches the backbone (DEC-016). It is
    never used to choose a weight. It runs on a copy in training mode and
    float32, so the model's weights and normalisation statistics are untouched.
    "Shared" means every backbone parameter except the final linear classifier.
    """
    probe = copy.deepcopy(model).train()
    head = {id(p) for p in probe.backbone.get_classifier().parameters()}
    shared = [p for p in probe.backbone.parameters() if id(p) not in head]
    out = probe.train_outputs(images)
    terms = objective.terms(out, y, criterion(out.disease.float(), y))
    norms = {}
    for name, term in terms.items():
        grads = torch.autograd.grad(term, shared, retain_graph=True, allow_unused=True)
        norms[name] = float(torch.sqrt(sum(g.float().pow(2).sum() for g in grads if g is not None)).item())
    norms.update({f"{name}_value": float(t.item()) for name, t in terms.items()})
    del probe
    return norms


def fixed_batch(dataset, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``n`` training items spread evenly over the dataset (so across classes); caller seeds first."""
    idx = np.unique(np.linspace(0, len(dataset) - 1, num=min(n, len(dataset))).astype(int))
    items = [dataset[int(i)] for i in idx]
    return torch.stack([it[0] for it in items]), torch.tensor([it[1] for it in items], dtype=torch.long)


# --------------------------------------------------------------------------- species head on PlantVillage validation

@torch.no_grad()
def predict_species(model: C3Model, name: str, loader, device: torch.device, use_amp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Species logits, crop labels and record indices on PlantVillage validation only (DEC-016)."""
    if name not in SPECIES_EVAL_SETS:
        raise ValueError(f"The species head is evaluated on {SPECIES_EVAL_SETS} only, not '{name}' (DEC-016)")
    model.eval()
    crops = np.array(crop_of_class())
    logits, labels, indices = [], [], []
    for images, y, idx in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model.species_logits(images.to(device, non_blocking=True))
        logits.append(out.float().cpu().numpy())
        labels.append(crops[y.numpy()])
        indices.append(idx.numpy())
    return np.concatenate(logits), np.concatenate(labels), np.concatenate(indices)


def crop_summary(species_logits: np.ndarray, crop_labels: np.ndarray, disease_logits: np.ndarray | None = None) -> dict:
    """Crop accuracy and per-crop recall of the species head, and the disease-derived crop accuracy."""
    pred = species_logits.argmax(1)
    out = {"images": int(len(crop_labels)), "crop_accuracy": float((pred == crop_labels).mean()),
           "per_crop_recall": {CROPS[k]: float((pred[crop_labels == k] == k).mean())
                               for k in range(NUM_CROPS) if (crop_labels == k).any()}}
    if disease_logits is not None:
        derived = np.array(crop_of_class())[disease_logits.argmax(1)]
        out["disease_derived_crop_accuracy"] = float((derived == crop_labels).mean())
    return out

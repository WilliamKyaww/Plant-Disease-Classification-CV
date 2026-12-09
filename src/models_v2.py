"""
Model registry for protocol v2 (task 2.01, DEC-004).

Every model is built from one pinned timm weight identifier, all pretrained on
ImageNet-1k only. The identifier is part of the model's description, which the
v2 runner writes into every run record.

The v1 registry (``src/model_registry.py``) is left unchanged for the
historical runs.
"""
from __future__ import annotations

from dataclasses import dataclass

import timm
import torch.nn as nn

try:
    from src.utils import NUM_CLASSES
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import NUM_CLASSES


@dataclass(frozen=True)
class ModelSpec:
    name: str        # project name used on the command line and in run identifiers
    weight_id: str   # timm model name with pretrained tag: the pinned weights
    family: str      # "cnn" or "transformer"
    role: str        # "core" or "reference"


MODEL_SPECS: dict[str, ModelSpec] = {
    spec.name: spec
    for spec in (
        ModelSpec("resnet50", "resnet50.tv2_in1k", "cnn", "core"),
        ModelSpec("convnext_tiny", "convnext_tiny.fb_in1k", "cnn", "core"),
        ModelSpec("vit_small", "deit_small_patch16_224.fb_in1k", "transformer", "core"),
        ModelSpec("swin_tiny", "swin_tiny_patch4_window7_224.ms_in1k", "transformer", "core"),
        ModelSpec("efficientnet_b0", "efficientnet_b0.ra_in1k", "cnn", "reference"),
    )
}

CORE_MODELS = tuple(name for name, spec in MODEL_SPECS.items() if spec.role == "core")

_ALIASES = {
    "resnet-50": "resnet50",
    "convnext-tiny": "convnext_tiny",
    "vit-small": "vit_small",
    "vit_small_16": "vit_small",
    "deit_small": "vit_small",
    "swin-tiny": "swin_tiny",
    "efficientnet-b0": "efficientnet_b0",
}

# Fields of timm's pretrained configuration copied into the run record.
_CFG_FIELDS = ("hf_hub_id", "input_size", "test_input_size", "interpolation",
               "crop_pct", "mean", "std", "license")


def get_spec(name: str) -> ModelSpec:
    """Return the spec for a project model name or alias; reject anything else."""
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in MODEL_SPECS:
        raise ValueError(f"Unknown model '{name}'. Supported: {', '.join(MODEL_SPECS)}")
    return MODEL_SPECS[key]


def build_model(name: str, num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build a model from its pinned weights with a new head of ``num_classes``.

    With ``pretrained=False`` the architecture is built with random weights; tests
    use this to avoid downloads.
    """
    spec = get_spec(name)
    return timm.create_model(spec.weight_id, pretrained=pretrained, num_classes=num_classes)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)


def describe(name: str, model: nn.Module) -> dict:
    """Facts about a built model for the run record."""
    spec = get_spec(name)
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    return {
        "model": spec.name,
        "weight_id": spec.weight_id,
        "family": spec.family,
        "role": spec.role,
        "timm_version": timm.__version__,
        "parameters": count_parameters(model),
        "trainable_parameters": count_parameters(model, trainable_only=True),
        "pretrained_cfg": {k: _jsonable(cfg.get(k)) for k in _CFG_FIELDS if k in cfg},
    }


def _jsonable(value):
    return list(value) if isinstance(value, tuple) else value

"""
Classification metrics for protocol v2 (task 2.11; protocol section 4).

For an evaluation set S with supported classes K(S):

- only images whose true class is in K(S) are scored;
- **full** prediction space (primary): argmax over all 15 outputs; a prediction
  outside K(S) is an error;
- **restricted** prediction space (sensitivity): argmax over the K(S) outputs only;
- macro-F1 is averaged over K(S); accuracy is over the scored images;
- the **matched source score** is the PlantVillage test partition scored with the
  same K(S), and the gap is the matched source score minus the score on S.

Undefined quantities (no true or no predicted images of a class) score 0 and the
class is flagged, never silently dropped.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable

import numpy as np

try:
    from src.utils import CLASS_NAMES, NUM_CLASSES
except ImportError:  # pragma: no cover - package-relative fallback
    from .utils import CLASS_NAMES, NUM_CLASSES

SPACES = ("full", "restricted")


def _classes(classes: Iterable[int]) -> np.ndarray:
    out = np.array(sorted(set(int(c) for c in classes)), dtype=int)
    if out.size == 0:
        raise ValueError("The supported class set is empty")
    if out.min() < 0 or out.max() >= NUM_CLASSES:
        raise ValueError(f"Supported classes must lie in 0..{NUM_CLASSES - 1}: {out.tolist()}")
    return out


def _labels(y: Iterable[int], name: str) -> np.ndarray:
    arr = np.asarray(y)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if arr.size and (not np.issubdtype(arr.dtype, np.integer)):
        raise ValueError(f"{name} must hold integer class indices")
    if arr.size and (arr.min() < 0 or arr.max() >= NUM_CLASSES):
        raise ValueError(f"{name} has class indices outside 0..{NUM_CLASSES - 1}")
    return arr.astype(int)


def supported_classes(labels: Iterable[int], mapped: Iterable[int], min_support: int) -> list[int]:
    """Mapped classes with at least ``min_support`` scored images.

    ``min_support`` has no default on purpose: its value is fixed in the
    protocol (task 1.14) and recorded with every result.
    """
    if min_support < 1:
        raise ValueError("min_support must be at least 1")
    counts = Counter(int(x) for x in labels)
    return [int(c) for c in _classes(mapped) if counts[int(c)] >= min_support]


def predict(logits, supported: Iterable[int], space: str = "full") -> np.ndarray:
    """Predicted class indices (0 to 14) in the chosen prediction space."""
    scores = np.asarray(logits, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != NUM_CLASSES:
        raise ValueError(f"logits must have shape (N, {NUM_CLASSES}); got {scores.shape}")
    if space == "full":
        return scores.argmax(axis=1)
    if space == "restricted":
        k = _classes(supported)
        return k[scores[:, k].argmax(axis=1)]
    raise ValueError(f"Unknown prediction space '{space}'. Use one of {SPACES}")


def confusion_matrix(y_true, y_pred) -> np.ndarray:
    """15 x 15 counts; rows are true classes, columns predicted classes."""
    t, p = _labels(y_true, "y_true"), _labels(y_pred, "y_pred")
    if t.shape != p.shape:
        raise ValueError("y_true and y_pred differ in length")
    return np.bincount(t * NUM_CLASSES + p, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES)


def _per_class(cm: np.ndarray, k: np.ndarray):
    tp = cm[k, k].astype(float)
    support = cm[k, :].sum(axis=1).astype(float)
    predicted = cm[:, k].sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        denom = precision + recall
        f1 = np.where(denom > 0, 2 * precision * recall / denom, 0.0)
    return precision, recall, f1, support, predicted


def macro_f1(y_true, y_pred, classes: Iterable[int]) -> float:
    """Macro-F1 over ``classes``; images whose true class is outside them are ignored."""
    k = _classes(classes)
    t, p = _labels(y_true, "y_true"), _labels(y_pred, "y_pred")
    keep = np.isin(t, k)
    _, _, f1, _, _ = _per_class(confusion_matrix(t[keep], p[keep]), k)
    return float(f1.mean())


def accuracy(y_true, y_pred, classes: Iterable[int]) -> float:
    """Accuracy over images whose true class is in ``classes``."""
    k = _classes(classes)
    t, p = _labels(y_true, "y_true"), _labels(y_pred, "y_pred")
    keep = np.isin(t, k)
    if not keep.any():
        raise ValueError("No image has a true class in the supported set")
    return float((t[keep] == p[keep]).mean())


def evaluate(y_true, logits, supported: Iterable[int], space: str = "full") -> dict:
    """Full metric set for one model on one evaluation set (JSON-serialisable)."""
    k = _classes(supported)
    t = _labels(y_true, "y_true")
    scores = np.asarray(logits, dtype=float)
    if scores.shape[0] != t.shape[0]:
        raise ValueError(f"{scores.shape[0]} logit rows for {t.shape[0]} labels")
    keep = np.isin(t, k)
    if not keep.any():
        raise ValueError("No image has a true class in the supported set")
    t_kept = t[keep]
    p_kept = predict(scores[keep], k, space)
    cm = confusion_matrix(t_kept, p_kept)
    precision, recall, f1, support, predicted = _per_class(cm, k)

    per_class, flags = [], []
    for i, c in enumerate(k.tolist()):
        entry = {
            "class_label": c,
            "clean_name": CLASS_NAMES[c],
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "predicted": int(predicted[i]),
        }
        per_class.append(entry)
        if support[i] == 0:
            flags.append(f"class {c}: no true images; recall and F1 set to 0")
        elif predicted[i] == 0:
            flags.append(f"class {c}: never predicted; precision set to 0")

    outside = int((~np.isin(p_kept, k)).sum())
    return {
        "space": space,
        "supported_classes": k.tolist(),
        "n_scored": int(keep.sum()),
        "n_not_scored": int((~keep).sum()),
        "accuracy": float((t_kept == p_kept).mean()),
        "macro_f1": float(f1.mean()),
        "predictions_outside_supported": outside,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
        "flags": flags,
    }


def gap(source: dict, target: dict, metrics: tuple[str, ...] = ("macro_f1", "accuracy")) -> dict:
    """Matched source score minus target score; refuses different class sets or spaces."""
    if source["supported_classes"] != target["supported_classes"]:
        raise ValueError("A gap is never computed between different class sets")
    if source["space"] != target["space"]:
        raise ValueError("A gap is never computed between different prediction spaces")
    return {m: source[m] - target[m] for m in metrics}

"""
Paired bootstrap intervals for protocol v2 (task 2.12; protocol section 9).

- Resampling is stratified by class: within each true class, groups are drawn
  with replacement, as many as the class has.
- A group is a leaf for PlantVillage (``Record.group``) and a single image for
  external sets, so images of one leaf are never split across a resample.
- Each resample scores every seed of a system and averages over seeds.
- For a comparison of two systems, both are scored on the same resample, and
  the interval is for the difference A minus B.

Intervals are percentile intervals. Seeds describe training variation only; the
interval comes from resampling test images (or leaves).
"""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Metric = Callable[[np.ndarray, np.ndarray], float]


class StratifiedGroupSampler:
    """Draws bootstrap index arrays that keep groups whole and class sizes fixed."""

    def __init__(self, labels: Sequence[int], groups: Sequence[str]):
        labels = np.asarray(labels)
        groups = np.asarray(groups)
        if labels.shape != groups.shape or labels.ndim != 1:
            raise ValueError("labels and groups must be one-dimensional and of equal length")
        if labels.size == 0:
            raise ValueError("Nothing to resample")
        members: dict[str, list[int]] = {}
        group_label: dict[str, int] = {}
        for i, (label, group) in enumerate(zip(labels.tolist(), groups.tolist())):
            if group_label.setdefault(group, label) != label:
                raise ValueError(f"Group '{group}' contains more than one class")
            members.setdefault(group, []).append(i)
        self.by_class: list[list[np.ndarray]] = []
        for label in sorted(set(group_label.values())):
            self.by_class.append([np.array(members[g]) for g, lab in group_label.items() if lab == label])

    def draw(self, rng: np.random.Generator) -> np.ndarray:
        parts = []
        for class_groups in self.by_class:
            picks = rng.integers(len(class_groups), size=len(class_groups))
            parts.extend(class_groups[j] for j in picks)
        return np.concatenate(parts)


def _seed_stack(preds: Sequence[Sequence[int]], n: int, name: str) -> np.ndarray:
    arr = np.asarray(preds)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[1] != n:
        raise ValueError(f"{name} must have shape (seeds, {n}); got {arr.shape}")
    return arr


def _mean_over_seeds(metric: Metric, y: np.ndarray, preds: np.ndarray) -> float:
    return float(np.mean([metric(y, p) for p in preds]))


def bootstrap(
    y_true: Sequence[int],
    preds_a: Sequence[Sequence[int]],
    groups: Sequence[str],
    metric: Metric,
    preds_b: Sequence[Sequence[int]] | None = None,
    n_resamples: int = 10_000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Percentile interval for a seed-averaged metric, or for a paired difference.

    ``preds_a`` and ``preds_b`` hold predicted class indices, one row per seed.
    ``metric(y_true, y_pred)`` must accept index arrays (for example
    ``functools.partial(metrics_v2.macro_f1, classes=K)``).
    """
    if not 0 < level < 1:
        raise ValueError("level must lie between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    y = np.asarray(y_true)
    a = _seed_stack(preds_a, y.size, "preds_a")
    b = None if preds_b is None else _seed_stack(preds_b, y.size, "preds_b")
    sampler = StratifiedGroupSampler(y, groups)
    rng = np.random.default_rng(seed)

    point_a = _mean_over_seeds(metric, y, a)
    point_b = None if b is None else _mean_over_seeds(metric, y, b)
    stats_a = np.empty(n_resamples)
    stats_b = None if b is None else np.empty(n_resamples)
    for r in range(n_resamples):
        idx = sampler.draw(rng)
        stats_a[r] = _mean_over_seeds(metric, y[idx], a[:, idx])
        if b is not None:
            stats_b[r] = _mean_over_seeds(metric, y[idx], b[:, idx])

    tail = (1 - level) / 2 * 100
    def interval(values: np.ndarray) -> list[float]:
        low, high = np.percentile(values, [tail, 100 - tail])
        return [float(low), float(high)]

    result = {
        "n_resamples": n_resamples,
        "seed": seed,
        "level": level,
        "n_images": int(y.size),
        "n_groups": int(sum(len(c) for c in sampler.by_class)),
        "seeds_a": int(a.shape[0]),
        "a": {"estimate": point_a, "interval": interval(stats_a)},
    }
    if b is not None:
        diff = stats_a - stats_b
        result["seeds_b"] = int(b.shape[0])
        result["b"] = {"estimate": point_b, "interval": interval(stats_b)}
        result["a_minus_b"] = {
            "estimate": point_a - point_b,
            "interval": interval(diff),
            "share_resamples_a_not_better": float(np.mean(diff <= 0)),
        }
    return result

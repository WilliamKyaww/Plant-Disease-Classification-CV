"""
Training runner for protocol v2 (tasks 2.06 to 2.10).

One run is one model, one condition, one seed. A run:

- trains for a fixed number of epochs with one warm-up epoch and cosine decay,
  AdamW, inverse-frequency class-weighted cross-entropy and, on CUDA, mixed
  precision (2.06); the final checkpoint is the one evaluated;
- saves a checkpoint after every epoch and resumes from it after an
  interruption; every epoch reseeds all random generators from (seed, epoch),
  so a resumed run reaches the same final state as an uninterrupted one (2.07);
- lives in a folder named by its experiment identifier; smoke runs carry a
  ``smoke-`` identifier and a separate folder; a completed run is never
  overwritten (2.08);
- writes ``run_record.json`` with weights, hyperparameters, library versions,
  GPU, code commit and clean-tree flag, manifest hashes, history, checkpoint
  hash and wall-clock time (2.09);
- saves per-image logits for every evaluation set, keyed by manifest path and
  manifest hash (2.10).

Command line (the same on Kaggle, Colab and locally)::

    python -m src.train_v2 --models resnet50 --seeds 41 --lr 1e-4
    python -m src.train_v2 --smoke --models resnet50 --seeds 41 --lr 1e-4 \
        --epochs 1 --max-per-class 8

Re-running the same command skips completed runs and resumes unfinished ones,
so a queue survives a lost session. Outputs go under ``--out-root``, else
``PDD_RUNS_DIR``, else ``runs/`` in the repository (ignored by Git).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from src import c3, data_v2, metrics_v2, models_v2, transforms_v2
    from src.utils import NUM_CLASSES, PROJECT_ROOT
except ImportError:  # pragma: no cover - package-relative fallback
    from . import c3, data_v2, metrics_v2, models_v2, transforms_v2
    from .utils import NUM_CLASSES, PROJECT_ROOT

RECORD_SCHEMA = "pdd-run-record/v2.0"
# A-*: component ablation on C1. C3: C2 plus species head and orthogonal constraint (src/c3.py).
CONDITIONS = ("C0", "C1", "C2", "A-BR", "A-LR", "C3")
GRADIENT_CHECK_IMAGES = 8   # smoke runs of C3: fixed batch for the per-term gradient norms
EVAL_SETS = ("pv_val", "pv_test", "plantdoc", "field_pv")
SMOKE_PREFIX = "smoke-"
LRCHECK_PREFIX = "lrcheck-"
FINISHED = ("complete", "failed")

# Config fields that may differ between an interrupted run and its resumption.
_RESUMABLE_FIELDS = ("num_workers",)


class RunExistsError(RuntimeError):
    """The run folder already holds a completed run."""


class ConfigMismatchError(RuntimeError):
    """An unfinished run exists with a different configuration."""


class ResumeStateError(ConfigMismatchError):
    """The saved checkpoint and the run record disagree about how far the run got."""


@dataclass
class RunConfig:
    model: str
    seed: int
    lr: float
    condition: str = "C0"
    epochs: int = 20
    warmup_epochs: int = 1
    batch_size: int = 32
    weight_decay: float = 1e-4
    image_size: int = 224
    amp: bool = True
    num_workers: int = 2
    smoke: bool = False
    lr_check: bool = False          # learning-rate check (task 3.02): PlantVillage validation only
    max_per_class: int = 0          # 0 = all images; smoke runs use a small subset
    eval_sets: tuple[str, ...] = EVAL_SETS
    pretrained: bool = True
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        self.model = models_v2.get_spec(self.model).name
        self.eval_sets = tuple(self.eval_sets)
        if self.condition not in CONDITIONS:
            raise ValueError(f"Condition '{self.condition}' is not implemented yet; have {CONDITIONS}")
        unknown = set(self.eval_sets) - set(EVAL_SETS)
        if unknown:
            raise ValueError(f"Unknown evaluation sets: {sorted(unknown)}")
        if self.epochs < 1 or not 0 <= self.warmup_epochs < self.epochs + 1:
            raise ValueError("Need epochs >= 1 and 0 <= warmup_epochs <= epochs")
        if self.lr <= 0 or self.batch_size < 1:
            raise ValueError("lr and batch_size must be positive")
        if self.max_per_class and not self.smoke:
            raise ValueError("A subset (max_per_class) is only allowed for smoke runs")
        if self.lr_check and self.smoke:
            raise ValueError("A run is either a smoke run or a learning-rate check, not both")
        if self.lr_check and set(self.eval_sets) - {"pv_val"}:
            raise ValueError("A learning-rate check evaluates PlantVillage validation only (task 3.02)")
        # C3: the full specification lives in the configuration, so it is recorded
        # and compared on resume like every other setting (DEC-016).
        self.extra = dict(self.extra)
        if self.condition == "C3":
            expected = c3.spec(self.model)
            if self.extra.setdefault("c3", expected) != expected:
                raise ValueError("config.extra['c3'] differs from the implemented C3 specification")
        elif "c3" in self.extra:
            raise ValueError("A C3 specification was given for a condition other than C3")

    @property
    def kind(self) -> str:
        return "smoke" if self.smoke else "lrcheck" if self.lr_check else "experiment"

    @property
    def run_id(self) -> str:
        base = f"{self.condition}-{self.model}-s{self.seed}-lr{format_lr(self.lr)}"
        prefix = {"smoke": SMOKE_PREFIX, "lrcheck": LRCHECK_PREFIX, "experiment": ""}[self.kind]
        return prefix + base

    def as_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out["eval_sets"] = list(self.eval_sets)
        return out


# --------------------------------------------------------------------------- utilities

def format_lr(lr: float) -> str:
    """Learning rate for identifiers: 3e-05 -> '3e-5', 0.0001 -> '1e-4', 0.00025 -> '2.5e-4'."""
    mantissa, exponent = f"{lr:.6e}".split("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{mantissa}e{int(exponent)}"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _write_json_atomic(path: str, payload: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
    os.replace(tmp, path)


def _save_atomic(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def epoch_seed(seed: int, epoch: int) -> int:
    """Seed for one epoch: fixed by (run seed, epoch), independent of resumption."""
    return seed * 1000 + epoch


def set_deterministic() -> None:
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _worker_init(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def code_state(repo_dir: str = PROJECT_ROOT) -> dict:
    """Code commit and whether the tree was clean; ``PDD_CODE_COMMIT`` overrides."""
    override = os.environ.get("PDD_CODE_COMMIT")
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True,
                                text=True, check=True, timeout=20).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo_dir,
                               capture_output=True, text=True, check=True, timeout=20).stdout.strip()
        state = {"commit": commit, "clean_tree": dirty == "", "source": "git"}
    except (OSError, subprocess.SubprocessError):
        state = {"commit": None, "clean_tree": None, "source": "unavailable"}
    if override:
        # Set by a platform entry script that downloaded the code archive of exactly
        # this commit; PDD_CODE_CLEAN=1 states that nothing was changed after download.
        state.update({"commit": override, "source": "PDD_CODE_COMMIT",
                      "clean_tree": os.environ.get("PDD_CODE_CLEAN") == "1" or state["clean_tree"]})
    return state


def environment() -> dict:
    import PIL
    import timm
    import torchvision
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "timm": timm.__version__,
        "numpy": np.__version__,
        "pillow": PIL.__version__,
        "cuda_available": torch.cuda.is_available(),
        "host": "kaggle" if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") else
                "colab" if os.path.isdir("/content") else "local",
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        env.update({"cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
                    "gpu_memory_gb": round(props.total_memory / 1024 ** 3, 2)})
    return env


def class_weights(labels: list[int], num_classes: int = NUM_CLASSES) -> torch.Tensor:
    """Inverse-frequency weights N / (C * n_c); a class absent from training gets 0."""
    counts = Counter(labels)
    n, present = len(labels), sum(1 for c in range(num_classes) if counts[c])
    return torch.tensor([n / (present * counts[c]) if counts[c] else 0.0 for c in range(num_classes)],
                        dtype=torch.float32)


def subset_per_class(records: list, max_per_class: int, seed: int = 0) -> list:
    """Deterministic subset of at most ``max_per_class`` records per class (smoke runs)."""
    if not max_per_class:
        return list(records)
    rng = random.Random(seed)
    by_class: dict[int, list] = {}
    for r in sorted(records, key=lambda r: r.path):
        by_class.setdefault(r.label, []).append(r)
    chosen = []
    for label in sorted(by_class):
        items = by_class[label]
        chosen.extend(items if len(items) <= max_per_class else rng.sample(items, max_per_class))
    return sorted(chosen, key=lambda r: r.path)


def lr_lambda(warmup_steps: int, total_steps: int):
    """Linear warm-up to the base rate, then cosine decay to zero, per optimiser step."""
    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return factor


# --------------------------------------------------------------------------- run folders

def run_dir(out_root: str, cfg: RunConfig) -> str:
    folder = {"smoke": "smoke", "lrcheck": "lrcheck", "experiment": "runs"}[cfg.kind]
    return os.path.join(out_root, folder, cfg.run_id)


def read_record(folder: str) -> dict | None:
    path = os.path.join(folder, "run_record.json")
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def is_complete(folder: str) -> bool:
    record = read_record(folder)
    return bool(record and record.get("status") == "complete")


def is_finished(folder: str) -> bool:
    """Complete, or failed (for example diverged); either way never rerun automatically."""
    record = read_record(folder)
    return bool(record and record.get("status") in FINISHED)


def _check_resumable(record: dict, cfg: RunConfig) -> None:
    old = {k: v for k, v in record["config"].items() if k not in _RESUMABLE_FIELDS}
    new = {k: v for k, v in cfg.as_dict().items() if k not in _RESUMABLE_FIELDS}
    if old != new:
        diff = sorted(k for k in set(old) | set(new) if old.get(k) != new.get(k))
        raise ConfigMismatchError(
            f"Unfinished run {cfg.run_id} has a different configuration ({', '.join(diff)}). "
            "Delete or move its folder deliberately before starting again."
        )


# --------------------------------------------------------------------------- loops

def _loader(dataset, cfg: RunConfig, shuffle: bool, seed: int, device: torch.device) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=shuffle, generator=generator,
                      num_workers=cfg.num_workers, worker_init_fn=_worker_init,
                      pin_memory=device.type == "cuda", drop_last=False)


def _autocast(device: torch.device, enabled: bool):
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=enabled)


@torch.no_grad()
def predict_logits(model: nn.Module, dataset, cfg: RunConfig, device: torch.device,
                   use_amp: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Logits, labels and record indices for every item, in dataset order."""
    model.eval()
    logits, labels, indices = [], [], []
    for images, y, idx in _loader(dataset, cfg, shuffle=False, seed=0, device=device):
        with _autocast(device, use_amp):
            out = model(images.to(device, non_blocking=True))
        logits.append(out.float().cpu().numpy())
        labels.append(y.numpy())
        indices.append(idx.numpy())
    if not logits:
        return np.zeros((0, NUM_CLASSES), np.float32), np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(logits), np.concatenate(labels), np.concatenate(indices)


def _train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp,
                     objective=None) -> dict:
    """One epoch. With a C3 ``objective`` the model returns ``c3.C3Outputs`` and the
    loss is the C3 total; ``train_loss`` is then the total and the parts are added."""
    model.train()
    if objective is not None:
        objective.reset()
    total_loss, correct, seen, skipped = 0.0, 0, 0, 0
    for images, y, _ in loader:
        images, y = images.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, use_amp):
            out = model(images)
            logits = out.disease if objective is not None else out
            loss = criterion(logits.float(), y)
        if objective is not None:
            loss = objective(out, y, loss)   # extra terms in float32, outside autocast
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss: {loss.item()}")
        scale = scaler.get_scale() if scaler.is_enabled() else None
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scale is not None and scaler.get_scale() < scale:
            skipped += 1   # the scaler found inf/NaN gradients and skipped this optimiser step
        scheduler.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    stats = {"train_loss": total_loss / seen, "train_acc": correct / seen, "skipped_steps": skipped}
    if objective is not None:
        stats.update(objective.epoch_stats())
    return stats


# --------------------------------------------------------------------------- one run

def train_run(cfg: RunConfig, train_ds, eval_sets: dict, out_root: str,
              manifests: dict | None = None, model_fn=None, stop_after_epochs: int | None = None,
              log=print) -> dict:
    """Train or resume one run and evaluate it; return the run record.

    ``eval_sets`` maps a set name to a ``ManifestDataset``; "pv_val" (if present)
    is also scored every epoch for the training history. ``manifests`` maps a set
    name (and "train") to its ``ManifestInfo``. ``model_fn(cfg)`` builds the model
    (default: the v2 registry). ``stop_after_epochs`` ends the call early to
    simulate an interruption (tests and controlled pauses).
    """
    folder = run_dir(out_root, cfg)
    if is_finished(folder):
        raise RunExistsError(f"{cfg.run_id} is already {read_record(folder)['status']} in {folder}; "
                             "it is never overwritten")
    os.makedirs(os.path.join(folder, "outputs"), exist_ok=True)
    ckpt_last = os.path.join(folder, "checkpoint_last.pt")
    record_path = os.path.join(folder, "run_record.json")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(cfg.amp and device.type == "cuda")
    set_deterministic()
    seed_everything(cfg.seed)
    is_c3 = cfg.condition == "C3"
    model_fn = model_fn or default_model
    model = model_fn(cfg).to(device)
    if is_c3 and not isinstance(model, c3.C3Model):
        raise TypeError("Condition C3 needs a c3.C3Model")
    plain = model.disease_model() if is_c3 else model   # what is saved, described and evaluated

    train_labels = [r.label for r in train_ds.records]
    weights = class_weights(train_labels)
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    objective = c3.C3Objective(train_labels, device) if is_c3 else None
    # The species head is part of the model before the optimiser is built, so AdamW trains it.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_ds) / cfg.batch_size)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(cfg.warmup_epochs * steps_per_epoch, cfg.epochs * steps_per_epoch))
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    record = read_record(folder)
    start_epoch = 0
    forward_diff = c3.forward_check(model, cfg.image_size, device) if is_c3 else None
    if record is not None and os.path.isfile(ckpt_last):
        _check_resumable(record, cfg)
        state = torch.load(ckpt_last, map_location=device, weights_only=False)
        if state["epoch"] != len(record["history"]):
            # The checkpoint and the record are written one after the other; a crash
            # between the two leaves them out of step. Refuse rather than guess.
            raise ResumeStateError(
                f"{cfg.run_id}: checkpoint is after epoch {state['epoch']} but the record has "
                f"{len(record['history'])} epochs of history. Inspect the folder before resuming.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        resume = {"at": _now(), "from_epoch": start_epoch, "environment": environment()}
        if is_c3:
            resume["c3_forward_check_max_abs_diff"] = forward_diff
        record["resumes"].append(resume)
        record["config"] = cfg.as_dict()
        log(f"[{cfg.run_id}] resuming after epoch {start_epoch}")
    else:
        try:
            describe = models_v2.describe(cfg.model, plain)
        except Exception:  # a test model outside the registry
            describe = {"model": cfg.model, "parameters": sum(p.numel() for p in plain.parameters())}
        if is_c3:
            describe["training_parameters"] = sum(p.numel() for p in model.parameters())
            describe["species_head"] = {"in_features": model.species_head.in_features,
                                        "out_features": model.species_head.out_features}
        record = {
            "schema": RECORD_SCHEMA,
            "run_id": cfg.run_id,
            "kind": cfg.kind,
            "status": "running",
            "created": _now(),
            "config": cfg.as_dict(),
            "model": describe,
            "transforms": {
                "train": transforms_v2.describe(train_ds.transform) if train_ds.transform else None,
                "eval": None,
            },
            "loss": {"type": "cross_entropy", "class_weights": [round(float(w), 6) for w in weights],
                     "train_class_counts": {str(k): v for k, v in sorted(Counter(train_labels).items())}},
            "optimiser": {"type": "AdamW", "lr": cfg.lr, "weight_decay": cfg.weight_decay,
                          "schedule": "linear warm-up then cosine to zero, stepped per batch",
                          "steps_per_epoch": steps_per_epoch},
            "amp_active": use_amp,
            "environment": environment(),
            "code": code_state(),
            "manifests": {k: dataclasses.asdict(v) for k, v in (manifests or {}).items()},
            "data": {"train_images": len(train_ds),
                     "eval_images": {name: len(ds) for name, ds in eval_sets.items()}},
            "history": [],
            "resumes": [],
            "train_seconds": 0.0,
        }
        first_eval = next(iter(eval_sets.values()), None)
        if first_eval is not None and first_eval.transform is not None:
            record["transforms"]["eval"] = transforms_v2.describe(first_eval.transform)
        if is_c3:
            record["loss"]["type"] = "c3: disease cross-entropy + species cross-entropy + channel orthogonal"
            record["loss_extra"] = {**objective.describe(),
                                    "total": cfg.extra["c3"]["total_loss"],
                                    "history_train_loss": "total objective; train_disease_loss is the "
                                                          "disease term alone (comparable with C0 to C2)"}
            record["c3"] = {"spec_version": cfg.extra["c3"]["version"],
                            "forward_check_max_abs_diff": forward_diff}
            if cfg.smoke:
                record["c3"]["gradient_norms"] = {"start": _gradient_check(model, objective, criterion,
                                                                           train_ds, cfg, device)}
        _write_json_atomic(record_path, record)
        log(f"[{cfg.run_id}] starting on {device} ({len(train_ds)} training images)")

    for epoch in range(start_epoch, cfg.epochs):
        if stop_after_epochs is not None and epoch - start_epoch >= stop_after_epochs:
            log(f"[{cfg.run_id}] stopping after epoch {epoch} as requested")
            return record
        tick = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        seed_everything(epoch_seed(cfg.seed, epoch))
        loader = _loader(train_ds, cfg, shuffle=True, seed=epoch_seed(cfg.seed, epoch), device=device)
        try:
            stats = _train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, use_amp,
                                     objective)
        except FloatingPointError as error:
            # A diverged run is a result of the learning-rate check, not a crash: record it.
            record.update({"status": "failed", "error": str(error), "failed_in_epoch": epoch + 1,
                           "updated": _now()})
            _write_json_atomic(record_path, record)
            raise
        if "pv_val" in eval_sets:
            logits, labels, _ = predict_logits(model, eval_sets["pv_val"], cfg, device, use_amp)
            stats["val_loss"] = float(nn.functional.cross_entropy(
                torch.from_numpy(logits), torch.from_numpy(labels).long()).item())
            stats["val_acc"] = float((logits.argmax(1) == labels).mean())
        stats.update({"epoch": epoch + 1, "lr_end": scheduler.get_last_lr()[0],
                      "seconds": round(time.time() - tick, 2)})
        if device.type == "cuda":
            stats["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 20, 1)
        _save_atomic({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                      "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                      "epoch": epoch + 1}, ckpt_last)
        record["history"].append(stats)
        record["train_seconds"] = round(record["train_seconds"] + stats["seconds"], 2)
        record["updated"] = _now()
        _write_json_atomic(record_path, record)
        log(f"[{cfg.run_id}] epoch {epoch + 1}/{cfg.epochs} " +
            " ".join(f"{k}={v:.4f}" for k, v in stats.items() if isinstance(v, float) and k != "seconds") +
            f" ({stats['seconds']:.0f}s)")

    if is_c3 and cfg.smoke:
        record.setdefault("c3", {}).setdefault("gradient_norms", {})["end"] = _gradient_check(
            model, objective, criterion, train_ds, cfg, device)
    return _finish(cfg, model, eval_sets, folder, record, device, use_amp, log)


def default_model(cfg: RunConfig) -> nn.Module:
    """The registry model; for C3 wrapped with its species head (``src.c3``)."""
    if cfg.condition == "C3":
        return c3.build_model(cfg.model, NUM_CLASSES, pretrained=cfg.pretrained)
    return models_v2.build_model(cfg.model, NUM_CLASSES, pretrained=cfg.pretrained)


def _gradient_check(model, objective, criterion, train_ds, cfg, device) -> dict:
    """Smoke runs of C3 only: per-term gradient norms on a fixed training batch.

    A check that each term reaches the backbone; never used to choose a
    weight (DEC-016). Random state is reseeded by every epoch, so the draws
    made here do not change training.
    """
    seed_everything(cfg.seed)
    images, y = c3.fixed_batch(train_ds, GRADIENT_CHECK_IMAGES)
    return c3.gradient_norms(model, objective, criterion, images.to(device), y.to(device))


def _species_on_validation(model, name, ds, cfg, device, use_amp, folder, disease_logits, disease_idx) -> dict:
    """C3: the species head's crop predictions on PlantVillage validation (DEC-016)."""
    loader = _loader(ds, cfg, shuffle=False, seed=0, device=device)
    logits, crops, idx = c3.predict_species(model, name, loader, device, use_amp)
    if not np.array_equal(idx, disease_idx):
        raise RuntimeError("Species and disease predictions are in different orders")
    out_path = os.path.join(folder, "outputs", f"{name}_species.npz")
    np.savez_compressed(out_path, logits=logits.astype(np.float32), crop_labels=crops.astype(np.int16),
                        paths=np.array([ds.records[i].path for i in idx]), crops=np.array(c3.CROPS),
                        run_id=np.array(cfg.run_id))
    return {"outputs": f"outputs/{name}_species.npz", "outputs_sha256": data_v2.sha256_file(out_path),
            **c3.crop_summary(logits, crops, disease_logits)}


def _finish(cfg, model, eval_sets, folder, record, device, use_amp, log) -> dict:
    """Save the final checkpoint, per-image logits and metrics; mark complete.

    For C3 the final checkpoint holds the plain disease model only (backbone and
    15-class head, the same keys as C0 to C2), so every loader reads it
    unchanged; the species head stays in ``checkpoint_last.pt`` until the run
    completes and is evaluated on PlantVillage validation only.
    """
    is_c3 = isinstance(model, c3.C3Model)
    plain = model.disease_model() if is_c3 else model
    final_path = os.path.join(folder, "checkpoint_final.pt")
    _save_atomic({"model": plain.state_dict(), "run_id": cfg.run_id,
                  "weight_id": record["model"].get("weight_id")}, final_path)
    record["checkpoint"] = {"path": os.path.basename(final_path),
                            "bytes": os.path.getsize(final_path),
                            "sha256": data_v2.sha256_file(final_path)}

    tick = time.time()
    record["evaluation"] = {}
    for name, ds in eval_sets.items():
        logits, labels, idx = predict_logits(model, ds, cfg, device, use_amp)
        paths = np.array([ds.records[i].path for i in idx])
        manifest = record["manifests"].get(name, {})
        out_path = os.path.join(folder, "outputs", f"{name}.npz")
        np.savez_compressed(out_path, logits=logits.astype(np.float32), labels=labels.astype(np.int16),
                            paths=paths, manifest_sha256=np.array(manifest.get("sha256", "")),
                            dataset=np.array(ds.dataset or ""), run_id=np.array(cfg.run_id))
        entry = {"outputs": f"outputs/{name}.npz", "outputs_sha256": data_v2.sha256_file(out_path),
                 "images": int(len(labels)), "manifest_sha256": manifest.get("sha256")}
        # PlantVillage sets support all 15 classes; external sets are scored later,
        # once the minimum class support (task 1.14) and DEC-014 are fixed.
        if name.startswith("pv_") and len(labels):
            present = sorted(set(labels.tolist()))
            result = metrics_v2.evaluate(labels, logits, present)
            entry.update({k: result[k] for k in ("accuracy", "macro_f1", "supported_classes", "flags")})
        if is_c3 and name in c3.SPECIES_EVAL_SETS:
            entry["species_head"] = _species_on_validation(model, name, ds, cfg, device, use_amp, folder,
                                                           logits, idx)
        record["evaluation"][name] = entry
        log(f"[{cfg.run_id}] evaluated {name}: {len(labels)} images" +
            (f", macro-F1 {entry['macro_f1']:.4f}" if "macro_f1" in entry else ""))

    if os.path.isfile(os.path.join(folder, "checkpoint_last.pt")):
        os.remove(os.path.join(folder, "checkpoint_last.pt"))
    record["eval_seconds"] = round(time.time() - tick, 2)
    record["status"] = "complete"
    record["completed"] = _now()
    _write_json_atomic(os.path.join(folder, "run_record.json"), record)
    log(f"[{cfg.run_id}] complete")
    return record


# --------------------------------------------------------------------------- command line

def build_datasets(cfg: RunConfig) -> tuple:
    """Training set, evaluation sets and their manifest information from the frozen manifests."""
    manifests = {}
    train_records, manifests["train"] = data_v2.load_split_v2("train")
    train_records = subset_per_class(train_records, cfg.max_per_class)
    train_ds = data_v2.ManifestDataset(train_records, transforms_v2.train_transform(cfg.condition, cfg.image_size))
    eval_tf = transforms_v2.eval_transform(cfg.image_size)
    eval_sets = {}
    for name in cfg.eval_sets:
        if name.startswith("pv_"):
            records, info = data_v2.load_split_v2(name[3:])
        else:
            records, info = data_v2.load_external(name)
        eval_sets[name] = data_v2.ManifestDataset(subset_per_class(records, cfg.max_per_class), eval_tf)
        manifests[name] = info
    return train_ds, eval_sets, manifests


def check_images(train_ds, eval_sets: dict) -> list[str]:
    """Missing image files, as ``set: path`` lines."""
    missing = []
    for name, ds in [("train", train_ds), *eval_sets.items()]:
        if ds.root is None:
            missing.append(f"{name}: no image folder; set {data_v2.ROOT_ENV[ds.dataset]}")
        else:
            missing += [f"{name}: {p}" for p in ds.missing_files()]
    return missing


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--models", required=True, help="comma-separated, e.g. resnet50,vit_small")
    p.add_argument("--seeds", default="41,42,43")
    p.add_argument("--lr", required=True,
                   help="learning rate, or a comma-separated list (one run per value)")
    p.add_argument("--condition", default="C0", choices=CONDITIONS)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--warmup-epochs", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--eval-sets", default=None,
                   help=f"default: {','.join(EVAL_SETS)}; pv_val for --lr-check")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--smoke", action="store_true", help="smoke run: smoke- identifier and folder")
    p.add_argument("--lr-check", action="store_true",
                   help="learning-rate check (task 3.02): lrcheck- identifier and folder")
    p.add_argument("--max-per-class", type=int, default=0, help="smoke runs only")
    p.add_argument("--out-root", default=None)
    p.add_argument("--notes", default="")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    out_root = args.out_root or os.environ.get("PDD_RUNS_DIR") or os.path.join(PROJECT_ROOT, "runs")
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lrs = [float(v) for v in args.lr.split(",") if v.strip()]
    if args.eval_sets:
        eval_sets = tuple(s.strip() for s in args.eval_sets.split(",") if s.strip())
    else:
        eval_sets = ("pv_val",) if args.lr_check else EVAL_SETS
    failures = 0
    for model, seed, lr in [(m, s, v) for m in models for s in seeds for v in lrs]:
        cfg = RunConfig(model=model, seed=seed, lr=lr, condition=args.condition,
                        epochs=args.epochs, warmup_epochs=args.warmup_epochs,
                        batch_size=args.batch_size, weight_decay=args.weight_decay,
                        amp=not args.no_amp, num_workers=args.num_workers, smoke=args.smoke,
                        lr_check=args.lr_check,
                        max_per_class=args.max_per_class,
                        eval_sets=eval_sets,
                        notes=args.notes)
        if is_finished(run_dir(out_root, cfg)):
            print(f"[{cfg.run_id}] already {read_record(run_dir(out_root, cfg))['status']}; skipped")
            continue
        train_ds, eval_data, manifests = build_datasets(cfg)
        missing = check_images(train_ds, eval_data)
        if missing:
            print(f"[{cfg.run_id}] {len(missing)} image files missing, e.g. {missing[:3]}")
            return 2
        try:
            train_run(cfg, train_ds, eval_data, out_root, manifests)
        except (ConfigMismatchError, FloatingPointError) as error:
            print(f"[{cfg.run_id}] FAILED: {error}")
            failures += 1
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

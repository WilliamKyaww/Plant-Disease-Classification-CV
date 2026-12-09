import time
import copy
from contextlib import nullcontext
import torch
import torch.nn as nn
from tqdm import tqdm

# Train model with validation tracking and optional early stopping
def train_model(model, criterion, optimizer, train_loader, val_loader,
                num_epochs: int = 10, device: str = "cpu",
                scheduler=None, early_stop_patience: int = 0,
                use_amp: bool = False):
    
    since = time.time()

    best_model_wts = copy.deepcopy(model.state_dict())
    best_val_acc = 0.0
    epochs_no_improve = 0

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "lr": [],
    }

    device_str = str(device)
    amp_enabled = bool(use_amp and torch.cuda.is_available() and device_str.startswith("cuda"))
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        print("-" * 40)
        val_loss_for_scheduler = None

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
                dataloader = train_loader
            else:
                model.eval()
                dataloader = val_loader

            running_loss = 0.0
            running_corrects = 0
            total_samples = 0

            progress = tqdm(dataloader, desc=f"{phase} epoch {epoch + 1}", leave=False)
            for inputs, labels in progress:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    amp_ctx = torch.autocast(device_type="cuda", enabled=amp_enabled) if amp_enabled else nullcontext()
                    with amp_ctx:
                        outputs = model(inputs)
                        loss = criterion(outputs, labels)
                        _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        if amp_enabled:
                            scaler.scale(loss).backward()
                            scaler.step(optimizer)
                            scaler.update()
                        else:
                            loss.backward()
                            optimizer.step()

                batch_size = inputs.size(0)
                running_loss += loss.item() * batch_size
                running_corrects += torch.sum(preds == labels).item()
                total_samples += batch_size

            epoch_loss = running_loss / total_samples
            epoch_acc = running_corrects / total_samples

            print(f"  {phase:>5s}  Loss: {epoch_loss:.4f}  Acc: {epoch_acc:.4f}")

            if phase == "train":
                history["train_loss"].append(epoch_loss)
                history["train_acc"].append(epoch_acc)
                # Record current learning rate
                current_lr = optimizer.param_groups[0]["lr"]
                history["lr"].append(current_lr)
            else:
                history["val_loss"].append(epoch_loss)
                history["val_acc"].append(epoch_acc)
                val_loss_for_scheduler = epoch_loss

                # Best model tracking
                if epoch_acc > best_val_acc:
                    best_val_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())
                    epochs_no_improve = 0
                else:
                    epochs_no_improve += 1

        # Step the scheduler (if provided) after each epoch.
        # ReduceLROnPlateau requires a monitored metric argument.
        if scheduler is not None:
            if scheduler.__class__.__name__ == "ReduceLROnPlateau":
                if val_loss_for_scheduler is None:
                    raise ValueError(
                        "ReduceLROnPlateau requires validation loss, but val phase loss was unavailable."
                    )
                scheduler.step(val_loss_for_scheduler)
            else:
                scheduler.step()

        # Early stopping
        if early_stop_patience > 0 and epochs_no_improve >= early_stop_patience:
            print(f"\nEarly stopping at epoch {epoch + 1} "
                  f"(no improvement for {early_stop_patience} epochs)")
            break

    elapsed = time.time() - since
    print(f"\nTraining complete in {elapsed / 60:.1f} min")
    print(f"Best val accuracy: {best_val_acc:.4f}")

    model.load_state_dict(best_model_wts)
    return model, history


@torch.no_grad()
# Evaluate model on dataset and return predictions + labels
def evaluate_model(model, dataloader, device: str = "cpu"):

    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    for inputs, labels in dataloader:
        inputs = inputs.to(device)
        labels = labels.to(device)

        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        _, preds = torch.max(outputs, 1)

        all_labels.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_probs.append(probs.cpu())

    all_probs = torch.cat(all_probs, dim=0)

    acc = sum(1 for l, p in zip(all_labels, all_preds) if l == p) / len(all_labels)
    print(f"Accuracy: {acc:.4f}  ({sum(1 for l, p in zip(all_labels, all_preds) if l == p)}/{len(all_labels)})")

    return all_labels, all_preds, all_probs


def save_model(model, path: str):
    """Save model state dict to disk."""
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(model, path: str, device: str = "cpu"):
    """Load model state dict from disk."""
    model.load_state_dict(torch.load(path, map_location=device))
    model.to(device)
    model.eval()
    print(f"Model loaded from {path}")
    return model


# Monte Carlo Dropout: run multiple forward passes with dropout enabled to estimate uncertainty
@torch.no_grad()
def mc_dropout_predict(model, inputs, n_forward: int = 30):
    """Deprecated (DEC-012, task 2.16); kept only for the record of v1.

    Not valid for any benchmark model: none has dropout above zero, and
    ``model.train()`` also switches BatchNorm to batch statistics, so the spread
    it reports is not dropout uncertainty. Protocol v2 uses seed ensembles and
    calibration instead; Monte Carlo dropout is the optional task 7.06.
    """
    import warnings
    warnings.warn(
        "mc_dropout_predict is deprecated and invalid for the benchmark models (DEC-012)",
        DeprecationWarning,
        stacklevel=2,
    )
    model.train()  # Enable dropout

    all_probs = []
    for _ in range(n_forward):
        outputs = model(inputs)
        probs = torch.softmax(outputs, dim=1)
        all_probs.append(probs.unsqueeze(0))

    all_probs = torch.cat(all_probs, dim=0)  # (n_forward, batch, num_classes)
    mean_probs = all_probs.mean(dim=0)
    std_probs = all_probs.std(dim=0)

    model.eval()
    return mean_probs, std_probs

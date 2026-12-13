
import argparse
import json
import math
import time
import random

import numpy as np
import torch

from hai_projeckt.ml.config import RESULTS_DIR, CHECKPOINTS_DIR
from training.checkpoints import save_checkpoint

from training.model_config import (
    BATCH_SIZE,
    LEARNING_RATE,
    FREEZE_BN_STATISTICS,
    NUM_WORKERS,
    NUM_EPOCHS,
    RANDOM_SEED,
    DEVICE,
    EARLY_STOPPING_ENABLED,
    EARLY_STOPPING_PATIENCE,
    EARLY_STOPPING_MIN_DELTA,
)

from training.dataloaders import create_dataloaders
from hai_projeckt.ml.model import load_pretrained_model
from training.losses import create_loss_function
from training.optimizers import create_optimizer
from training.train import train_one_epoch
from training.evaluate import validate_one_epoch
from training.early_stopping import EarlyStopping


def set_random_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(requested_device=DEVICE):
    """Select the execution device."""

    if requested_device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA requested but unavailable."
            )

    if requested_device not in ("cpu", "cuda"):
        raise ValueError("Invalid execution device.")

    return torch.device(requested_device)


def save_training_history(history, output_path):
    """Save training history as a JSON file."""

    # Ensure the output directory exists.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = output_path.with_suffix(".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4,
            allow_nan=False,
        )
    temporary_path.replace(output_path)


def run_training(
    num_epochs=NUM_EPOCHS,
    requested_device=DEVICE,
    run_name="pretrained_finetune",
    early_stopping=EARLY_STOPPING_ENABLED,
    patience=EARLY_STOPPING_PATIENCE,
    min_delta=EARLY_STOPPING_MIN_DELTA,
):
    """Execute the complete multi-epoch training process."""

    if num_epochs <= 0:
        raise ValueError("Number of epochs must be positive.")

    if not run_name or run_name in (".", "..") or any(c in run_name for c in "/\\:"):
        raise ValueError("Use a simple run name without path separators.")

    # Initialize the training environment.
    set_random_seed(RANDOM_SEED)

    device = select_device(requested_device)

    train_loader, val_loader, _ = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    model = load_pretrained_model(device=device)
    model.requires_grad_(True)

    criterion = create_loss_function().to(device)

    optimizer = create_optimizer(model)

    run_config = {
        "num_epochs": num_epochs,
        "device": str(device),
        "num_workers": NUM_WORKERS,
        "early_stopping": early_stopping,
        "patience": patience,
        "min_delta": min_delta,
        "epoch_zero_validation": True,
        "epoch_zero_checkpoint": True,
    }

    # Initialize training history.
    history = []

    history_path = (
        RESULTS_DIR / run_name / "training_history.json"
    )
    # Define checkpoint output paths.
    checkpoint_dir = CHECKPOINTS_DIR / run_name

    best_checkpoint_path = checkpoint_dir / "best_model.pt"

    last_checkpoint_path = checkpoint_dir / "last_model.pt"

    # Prevent overwriting checkpoints from previous experiments.
    if checkpoint_dir.exists():
        raise FileExistsError(
            f"Checkpoint directory already exists: {checkpoint_dir}"
        )

    # Initialize the best validation score.
    best_mean_iou = float("-inf")
    # Initialize the optional early stopping mechanism.
    stopper = None

    if early_stopping:
        stopper = EarlyStopping(
            patience=patience,
            min_delta=min_delta,
        )


    # Prevent accidentally overwriting previous experiments.
    if history_path.exists():
        raise FileExistsError(
            f"Training history already exists: {history_path}"
        )

    print("\n--- Training Configuration ---")

    print("Device:", device)
    print("Epochs:", num_epochs)
    print("Batch size:", BATCH_SIZE)
    print("Learning rate:", LEARNING_RATE)
    print("Freeze BN statistics:", FREEZE_BN_STATISTICS)
    print("Early stopping:", early_stopping)

    if stopper is not None:
        print("Patience:", patience)
        print("Minimum improvement:", min_delta)
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))

    print("\n--- Training Started ---", flush=True)

    training_start = time.perf_counter()

    # Evaluate the untouched pretrained model before any optimizer step.
    baseline_start = time.perf_counter()
    # Validation DataLoader iteration consumes Torch RNG state. Preserve it
    # so the first training shuffle is not changed by epoch-zero evaluation.
    rng_devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=rng_devices):
        baseline_results = validate_one_epoch(
            model=model, val_loader=val_loader, criterion=criterion, device=device
        )
    if device.type == "cuda":
        torch.cuda.synchronize()
    baseline_duration = time.perf_counter() - baseline_start
    baseline_results["per_class_iou"] = [
        None if math.isnan(score) else score
        for score in baseline_results["per_class_iou"]
    ]
    best_mean_iou = baseline_results["mean_iou"]
    if not math.isfinite(best_mean_iou):
        raise RuntimeError("Non-finite baseline validation mIoU.")

    # Epoch zero has no training metrics and no optimizer updates.
    history.append({
        "epoch": 0,
        "train": None,
        "validation": baseline_results,
        "duration_seconds": baseline_duration,
    })
    for path in (best_checkpoint_path, last_checkpoint_path):
        save_checkpoint(
            output_path=path, model=model, optimizer=optimizer, epoch=0,
            best_mean_iou=best_mean_iou, train_results=None,
            val_results=baseline_results, run_config=run_config,
        )
    save_training_history(history, history_path)
    if stopper is not None:
        stopper.step(best_mean_iou)
    print(f"Epoch 0 | Pretrained validation mIoU: {best_mean_iou:.4%}", flush=True)

    # Execute training and validation for each epoch.
    for epoch in range(1, num_epochs + 1):

        epoch_start = time.perf_counter()

        train_results = train_one_epoch(
            model=model,
            train_loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        val_results = validate_one_epoch(
            model=model,
            val_loader=val_loader,
            criterion=criterion,
            device=device,
        )

        # Synchronize GPU operations before measuring time.
        if device.type == "cuda":
            torch.cuda.synchronize()

        epoch_duration = (
            time.perf_counter() - epoch_start
        )

        # Convert undefined IoU values to JSON-compatible null.
        val_results["per_class_iou"] = [
            None if math.isnan(score) else score
            for score in val_results["per_class_iou"]
        ]

        # Record epoch results.
        epoch_results = {
            "epoch": epoch,
            "train": train_results,
            "validation": val_results,
            "duration_seconds": epoch_duration,
        }

        history.append(epoch_results)

        # Save history after every completed epoch.
        save_training_history(
            history,
            history_path,
        )


        # Retrieve the current validation mIoU.
        current_mean_iou = val_results["mean_iou"]
        if not math.isfinite(current_mean_iou):
            raise RuntimeError("Non-finite validation mIoU.")

        # Check whether the model has improved.
        is_best = current_mean_iou > best_mean_iou

        if is_best:

            best_mean_iou = current_mean_iou

            # Save the best-performing model.
            save_checkpoint(
                output_path=best_checkpoint_path,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_mean_iou=best_mean_iou,
                train_results=train_results,
                val_results=val_results,
                run_config=run_config,
            )

        # Always save the most recent model.
        save_checkpoint(
            output_path=last_checkpoint_path,
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            best_mean_iou=best_mean_iou,
            train_results=train_results,
            val_results=val_results,
            run_config=run_config,
        )


        # Display epoch progress.
        print(
            f"\nEpoch {epoch}/{num_epochs}"
            f" | Duration: {epoch_duration:.2f}s"
        )

        print(
            f"Train | "
            f"Loss: {train_results['loss']:.6f} | "
            f"Accuracy: {train_results['pixel_accuracy']:.2%} | "
            f"mIoU: {train_results['mean_iou']:.2%}"
        )

        print(
            f"Val   | "
            f"Loss: {val_results['loss']:.6f} | "
            f"Accuracy: {val_results['pixel_accuracy']:.2%} | "
            f"mIoU: {val_results['mean_iou']:.2%}",
            flush=True,
        )

        # Display a message when a new best model is saved.
        if is_best:
            print(
                f"New best model saved | "
                f"mIoU: {best_mean_iou:.4%}",
                flush=True,
            )

        # Check whether training should stop early.
        if stopper is not None:

            should_stop = stopper.step(current_mean_iou)

            print(
                f"Early stopping patience: "
                f"{stopper.counter}/{stopper.patience}",
                flush=True,
            )

            if should_stop:
                print(
                    f"\nEarly stopping triggered at epoch {epoch}.",
                    flush=True,
                )
                break

    total_duration = (
        time.perf_counter() - training_start
    )

    print("\n--- Training Completed ---")

    print(f"Total duration: {total_duration:.2f} seconds")
    print("History saved to:", history_path)
    print(f"Best validation mIoU: {best_mean_iou:.4%}")

    print("Best checkpoint:", best_checkpoint_path)

    print("Last checkpoint:", last_checkpoint_path)
    return history


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Train the terrain segmentation model."
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=NUM_EPOCHS,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default=DEVICE,
    )

    parser.add_argument(
        "--run-name",
        default="pretrained_finetune",
    )
    parser.add_argument(
        "--early-stopping",
        action=argparse.BooleanOptionalAction,
        default=EARLY_STOPPING_ENABLED,
        help="Enable or disable early stopping.",
    )

    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="Epochs without meaningful improvement.",
    )

    parser.add_argument(
        "--min-delta",
        type=float,
        default=EARLY_STOPPING_MIN_DELTA,
        help="Minimum meaningful improvement in validation mIoU.",
    )

    args = parser.parse_args()

    run_training(
        num_epochs=args.epochs,
        requested_device=args.device,
        run_name=args.run_name,
        early_stopping=args.early_stopping,
        patience=args.patience,
        min_delta=args.min_delta,
    )

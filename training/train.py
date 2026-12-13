
import math
import torch

from training.model_config import NUM_CLASSES, IGNORE_INDEX, FREEZE_BN_STATISTICS

from training.metrics import (
    compute_confusion_matrix,
    compute_pixel_accuracy,
    compute_mean_iou,
)


def set_training_mode(model):
    """Enable training while preserving pretrained BN running statistics."""
    model.train()
    if FREEZE_BN_STATISTICS:
        for module in model.modules():
            if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
                # eval() does not disable gradients for BN weights or biases.
                module.eval()


def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device,
):
    """Train the segmentation model for one epoch."""

    # Enable training mode with the configured BN policy.
    set_training_mode(model)
    criterion.to(device)

    # Initialize epoch statistics.
    total_loss = 0.0
    total_valid_pixels = 0
    total_supervised_pixels = 0
    unsupervised_batches = 0
    processed_batches = 0
    skipped_batches = 0

    # Initialize the accumulated confusion matrix.
    total_matrix = torch.zeros(
        (NUM_CLASSES, NUM_CLASSES),
        dtype=torch.long,
        device=device,
    )

    # Iterate through all training batches.
    for images, masks in train_loader:

        # Transfer data to the execution device.
        images = images.to(device)
        masks = masks.to(device)

        # Count valid ground-truth pixels.
        valid_pixels = (
            masks != IGNORE_INDEX
        ).sum().item()

        # Count only active targets for loss weighting.
        supervised_pixels = (criterion.prepare_targets(masks) != IGNORE_INDEX).sum().item()

        # Skip batches containing only ignored pixels.
        if valid_pixels == 0:
            skipped_batches += 1
            continue

        # No optimization or batch-normalization update for inactive-only batches.
        if supervised_pixels == 0:
            unsupervised_batches += 1
            model.eval()
            with torch.no_grad():
                predictions = criterion.predict_cosia(model(images))
                total_matrix += compute_confusion_matrix(predictions, masks)
            set_training_mode(model)
            total_valid_pixels += valid_pixels
            processed_batches += 1
            continue

        # Clear gradients from the previous batch.
        optimizer.zero_grad(set_to_none=True)

        # Forward propagation.
        logits = model(images)

        # Calculate segmentation loss.
        loss = criterion(logits, masks)

        # Stop training if the loss becomes invalid.
        loss_value = loss.item()

        if not math.isfinite(loss_value):
            raise RuntimeError(
                "Non-finite training loss detected."
            )

        # Backpropagation.
        loss.backward()

        # Update model parameters.
        optimizer.step()

        # Calculate metrics without tracking gradients.
        with torch.no_grad():

            predictions = criterion.predict_cosia(logits)

            batch_matrix = compute_confusion_matrix(
                predictions,
                masks,
            )

            total_matrix += batch_matrix

        # Accumulate loss weighted by supervised pixel count.
        total_loss += loss_value * supervised_pixels
        total_supervised_pixels += supervised_pixels

        total_valid_pixels += valid_pixels
        processed_batches += 1

    # Prevent division by zero.
    if total_valid_pixels == 0:
        raise RuntimeError(
            "No valid training pixels found."
        )

    # Calculate epoch-level metrics.
    if total_supervised_pixels == 0:
        raise RuntimeError("No supervised pixels found in epoch.")
    epoch_loss = total_loss / total_supervised_pixels

    pixel_accuracy = compute_pixel_accuracy(
        total_matrix
    )

    mean_iou = compute_mean_iou(
        total_matrix
    )

    # Return the training results.
    return {
        "loss": epoch_loss,
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": mean_iou,
        "valid_pixels": total_valid_pixels,
        "supervised_pixels": total_supervised_pixels,
        "unsupervised_batches": unsupervised_batches,
        "processed_batches": processed_batches,
        "skipped_batches": skipped_batches,
    }

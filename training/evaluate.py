
import math
import torch

from training.model_config import NUM_CLASSES, IGNORE_INDEX

from training.metrics import (
    compute_confusion_matrix,
    compute_pixel_accuracy,
    compute_per_class_iou,
    compute_mean_iou,
)


def validate_one_epoch(
    model,
    val_loader,
    criterion,
    device,
    *,
    return_confusion_matrix=False,
):
    """Evaluate the segmentation model for one epoch."""

    # Enable evaluation mode.
    model.eval()
    criterion.to(device)

    # Initialize validation statistics.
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

    # Disable gradient tracking during validation.
    with torch.inference_mode():

        for images, masks in val_loader:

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

            # Forward propagation.
            logits = model(images)

            if supervised_pixels == 0:
                unsupervised_batches += 1

            # Calculate validation loss.
            loss = criterion(logits, masks)

            loss_value = loss.item()

            # Detect invalid loss values.
            if not math.isfinite(loss_value):
                raise RuntimeError(
                    "Non-finite validation loss detected."
                )

            # Generate predicted class IDs.
            predictions = criterion.predict_cosia(logits)

            # Calculate the batch confusion matrix.
            batch_matrix = compute_confusion_matrix(
                predictions,
                masks,
            )

            # Accumulate confusion matrices.
            total_matrix += batch_matrix

            # Accumulate pixel-weighted loss.
            total_loss += loss_value * supervised_pixels
            total_supervised_pixels += supervised_pixels

            total_valid_pixels += valid_pixels
            processed_batches += 1

    # Prevent division by zero.
    if total_valid_pixels == 0:
        raise RuntimeError(
            "No valid validation pixels found."
        )

    # Calculate dataset-level metrics.
    if total_supervised_pixels == 0:
        raise RuntimeError("No supervised pixels found in epoch.")
    epoch_loss = total_loss / total_supervised_pixels

    pixel_accuracy = compute_pixel_accuracy(
        total_matrix
    )

    mean_iou = compute_mean_iou(
        total_matrix
    )

    per_class_iou = compute_per_class_iou(
        total_matrix
    )

    # Return the validation results.
    results = {
        "loss": epoch_loss,
        "pixel_accuracy": pixel_accuracy,
        "mean_iou": mean_iou,
        "per_class_iou": per_class_iou.cpu().tolist(),
        "valid_pixels": total_valid_pixels,
        "supervised_pixels": total_supervised_pixels,
        "unsupervised_batches": unsupervised_batches,
        "processed_batches": processed_batches,
        "skipped_batches": skipped_batches,
    }

    # Keep training history unchanged unless explicitly requested.
    if return_confusion_matrix:
        results["confusion_matrix"] = total_matrix.cpu().tolist()
    return results

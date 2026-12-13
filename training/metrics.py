
import torch

from training.model_config import NUM_CLASSES, IGNORE_INDEX


def compute_confusion_matrix(
    predictions,
    targets,
    num_classes=NUM_CLASSES,
    ignore_index=IGNORE_INDEX,
):
    """Compute a confusion matrix for semantic segmentation."""

    # Ensure predictions and targets have matching dimensions.
    if predictions.shape != targets.shape:
        raise ValueError(
            "Predictions and targets must have matching shapes."
        )

    # Flatten the segmentation masks into one-dimensional tensors.
    predictions = predictions.reshape(-1).long()
    targets = targets.reshape(-1).long()

    # Exclude Undefined ground-truth pixels.
    valid_mask = targets != ignore_index

    predictions = predictions[valid_mask]
    targets = targets[valid_mask]

    # Validate the remaining ground-truth class IDs.
    if torch.any((targets < 0) | (targets >= num_classes)):
        raise ValueError("Invalid ground-truth class IDs.")

    # Validate the remaining predicted class IDs.
    if torch.any(
        (predictions < 0) | (predictions >= num_classes)
    ):
        raise ValueError("Invalid predicted class IDs.")

    # Encode each ground-truth and prediction pair.
    indices = targets * num_classes + predictions

    # Count occurrences of every possible class pair.
    confusion_matrix = torch.bincount(
        indices,
        minlength=num_classes ** 2,
    )

    # Reshape the counts into a square confusion matrix.
    confusion_matrix = confusion_matrix.reshape(
        num_classes,
        num_classes,
    )

    return confusion_matrix




def compute_pixel_accuracy(confusion_matrix):
    """Calculate overall pixel accuracy."""

    # Count correctly classified pixels.
    correct_pixels = confusion_matrix.diag().sum().item()

    # Count all evaluated pixels.
    total_pixels = confusion_matrix.sum().item()

    # Handle cases where no valid pixels are available.
    if total_pixels == 0:
        return float("nan")

    # Calculate the proportion of correct predictions.
    pixel_accuracy = correct_pixels / total_pixels

    return pixel_accuracy


def compute_per_class_iou(confusion_matrix,ignore_index=IGNORE_INDEX,):
    """Calculate Intersection over Union for each class."""

    # Convert counts to floating point for division.
    matrix = confusion_matrix.to(torch.float64)

    # Correct predictions for each class.
    true_positives = matrix.diag()

    # Incorrect predictions assigned to each class.
    false_positives = matrix.sum(dim=0) - true_positives

    # Ground-truth pixels missed for each class.
    false_negatives = matrix.sum(dim=1) - true_positives

    # Calculate the union for each class.
    union = (
        true_positives
        + false_positives
        + false_negatives
    )

    # Initialize IoU values as undefined.
    iou = torch.full_like(union, float("nan"))

    # Calculate IoU only for classes with a nonzero union.
    valid_classes = union > 0

    iou[valid_classes] = (
        true_positives[valid_classes]
        / union[valid_classes]
    )

    # Exclude Undefined from class-specific evaluation.
    if 0 <= ignore_index < len(iou):
        iou[ignore_index] = float("nan")

    return iou


def compute_mean_iou(
    confusion_matrix,
    ignore_index=IGNORE_INDEX,
):
    """Calculate mean Intersection over Union."""

    # Calculate IoU for each terrain class.
    per_class_iou = compute_per_class_iou(
        confusion_matrix,
        ignore_index=ignore_index,
    )

    # Exclude undefined IoU values.
    valid_classes = ~torch.isnan(per_class_iou)

    # Handle cases where no classes can be evaluated.
    if not valid_classes.any().item():
        return float("nan")

    # Calculate the mean across evaluable classes.
    mean_iou = per_class_iou[valid_classes].mean().item()

    return mean_iou

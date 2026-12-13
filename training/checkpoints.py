
import torch
from pathlib import Path
from hai_projeckt.ml.model_config import MODEL_REPO_ID, MODEL_REVISION, MODEL_FILENAME, MODEL_SHA256, RGB_MEAN, RGB_STD, RGB_BANDS
from hai_projeckt.ml.class_mapping import FLAIR_TO_COSIA, ACTIVE_FLAIR_IDS, INACTIVE_FLAIR_IDS

from training.model_config import (
    IN_CHANNELS,
    NUM_CLASSES,
    MODEL_ARCHITECTURE,
    ENCODER_NAME,
    IMAGE_SIZE,
    IGNORE_INDEX,
    BATCH_SIZE,
    LEARNING_RATE,
    FREEZE_BN_STATISTICS,
    RANDOM_SEED,
    MONITOR_METRIC,
)


def save_checkpoint(
    output_path,
    model,
    optimizer,
    epoch,
    best_mean_iou,
    train_results,
    val_results,
    run_config=None,
):
    """Save model weights and training state."""

    output_path = Path(output_path)
    # Ensure the checkpoint directory exists.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Construct the checkpoint dictionary.
    checkpoint = {
        "epoch": epoch,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_mean_iou": best_mean_iou,

        "train_metrics": train_results,

        "validation_metrics": val_results,

        "model_config": {
            "in_channels": IN_CHANNELS,
            "num_classes": NUM_CLASSES,
            "architecture": MODEL_ARCHITECTURE,
            "encoder_name": ENCODER_NAME,
            "output_class_order": "FLAIR",
            "target_class_order": "CoSIA",
            "flair_to_cosia": dict(FLAIR_TO_COSIA),
            "active_flair_ids": list(ACTIVE_FLAIR_IDS),
            "inactive_flair_ids": list(INACTIVE_FLAIR_IDS),
            "rgb_mean": RGB_MEAN,
            "rgb_std": RGB_STD,
            "rgb_bands": RGB_BANDS,
            "pretrained_repository": MODEL_REPO_ID,
            "pretrained_revision": MODEL_REVISION,
            "pretrained_filename": MODEL_FILENAME,
            "pretrained_sha256": MODEL_SHA256,
            "image_size": IMAGE_SIZE,
            "ignore_index": IGNORE_INDEX,
        },

        "training_config": {
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "random_seed": RANDOM_SEED,
            "monitor_metric": MONITOR_METRIC,
            "loss": "active_class_cross_entropy",
            "optimizer": "Adam",
            "augmentation": False,
            "freeze_bn_statistics": FREEZE_BN_STATISTICS,
            **(run_config or {}),
        },
    }

    # Save to a temporary file first.
    # This reduces the risk of corrupting an existing checkpoint.
    temporary_path = output_path.with_suffix(".tmp")

    torch.save(checkpoint, temporary_path)

    # Replace the destination after successful saving.
    temporary_path.replace(output_path)


def load_checkpoint(checkpoint_path, device="cpu"):
    """Load a saved checkpoint onto the requested device."""

    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    return checkpoint

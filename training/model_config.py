"""Training configuration for pretrained terrain segmentation."""

# Import shared model parameters to avoid duplication.
from hai_projeckt.ml.model_config import (
    MODEL_ARCHITECTURE,
    ENCODER_NAME,
    IN_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    IGNORE_INDEX,
)


# --------------------------------------------------
# Fine-tuning configuration
# --------------------------------------------------

# Initial batch size for GPU training.
BATCH_SIZE = 2

# Lower learning rate for pretrained model fine-tuning.
LEARNING_RATE = 1e-6

# Preserve pretrained BN running statistics; affine parameters remain trainable.
FREEZE_BN_STATISTICS = True

# Seed for reproducible experiments.
RANDOM_SEED = 42

# Maximum number of training epochs.
NUM_EPOCHS = 30

# Number of DataLoader worker processes.
NUM_WORKERS = 0

# Automatically select CUDA when available.
DEVICE = "auto"


# --------------------------------------------------
# Model selection configuration
# --------------------------------------------------

# Primary metric for selecting the best model.
MONITOR_METRIC = "mean_iou"


# --------------------------------------------------
# Early stopping configuration
# --------------------------------------------------

EARLY_STOPPING_ENABLED = True
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MIN_DELTA = 0.0001

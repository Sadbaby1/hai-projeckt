
"""Semantic class mapping between FLAIR and CoSIA."""

import numpy as np

from hai_projeckt.ml.model_config import NUM_CLASSES


# --------------------------------------------------
# FLAIR-to-CoSIA class correspondence
# --------------------------------------------------

# Source:
# https://huggingface.co/IGNF/FLAIR-INC_rgb_15cl_resnet34-unet
# https://github.com/IGNF/FLAIR-HUB

# Zero-based FLAIR output indices mapped to CoSIA IDs.
FLAIR_TO_COSIA = {
    0: 0,    # Building
    1: 4,    # Pervious surface
    2: 3,    # Impervious surface
    3: 5,    # Bare soil
    4: 6,    # Water
    5: 13,   # Coniferous
    6: 12,   # Deciduous
    7: 14,   # Brushwood
    8: 11,   # Vineyard
    9: 8,    # Herbaceous vegetation
    10: 9,   # Agricultural land
    11: 10,  # Plowed land
    12: 2,   # Swimming pool
    13: 7,   # Snow
    14: 15,  # Clear cut
    15: 17,  # Mixed
    16: 16,  # Ligneous
    17: 1,   # Greenhouse
    18: 18,  # Other / Undefined
}

# Reverse mapping for converting CoSIA IDs to FLAIR.
COSIA_TO_FLAIR = {
    cosia_id: flair_id
    for flair_id, cosia_id in FLAIR_TO_COSIA.items()
}


# --------------------------------------------------
# Pretrained class configuration
# --------------------------------------------------

# Classes excluded during original IGN model training.
INACTIVE_FLAIR_IDS = (14, 15, 16, 18)

ACTIVE_FLAIR_IDS = tuple(
    class_id
    for class_id in range(NUM_CLASSES)
    if class_id not in INACTIVE_FLAIR_IDS
)

# Corresponding CoSIA class identifiers.
INACTIVE_COSIA_IDS = tuple(
    sorted(
        FLAIR_TO_COSIA[class_id]
        for class_id in INACTIVE_FLAIR_IDS
    )
)

ACTIVE_COSIA_IDS = tuple(
    sorted(
        FLAIR_TO_COSIA[class_id]
        for class_id in ACTIVE_FLAIR_IDS
    )
)


# --------------------------------------------------
# Class lookup arrays
# --------------------------------------------------

# Lookup arrays enable vectorized class translation.
FLAIR_TO_COSIA_LOOKUP = np.asarray(
    [
        FLAIR_TO_COSIA[class_id]
        for class_id in range(NUM_CLASSES)
    ],
    dtype=np.int64
)

COSIA_TO_FLAIR_LOOKUP = np.asarray(
    [
        COSIA_TO_FLAIR[class_id]
        for class_id in range(NUM_CLASSES)
    ],
    dtype=np.int64
)


def validate_class_ids(class_ids: np.ndarray) -> None:
    """Ensure an array contains valid integer class IDs."""

    if not np.issubdtype(class_ids.dtype, np.integer):
        raise ValueError("Class IDs must be integers")

    if np.any(class_ids < 0) or np.any(
        class_ids >= NUM_CLASSES
    ):
        raise ValueError("Class IDs are outside the valid range")


def flair_to_cosia(predictions: np.ndarray) -> np.ndarray:
    """Translate FLAIR predictions into CoSIA class IDs."""

    validate_class_ids(predictions)

    return FLAIR_TO_COSIA_LOOKUP[predictions]


def cosia_to_flair(labels: np.ndarray) -> np.ndarray:
    """Translate CoSIA labels into FLAIR class indices."""

    validate_class_ids(labels)

    return COSIA_TO_FLAIR_LOOKUP[labels]

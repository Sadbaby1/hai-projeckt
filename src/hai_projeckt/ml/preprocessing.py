
"""Shared RGB preprocessing for terrain segmentation."""

from pathlib import Path

import numpy as np
import rasterio

from hai_projeckt.ml.model_config import (
    IN_CHANNELS,
    IMAGE_SIZE,
    RGB_BANDS,
    RGB_MEAN,
    RGB_STD,
)


def load_rgb_image(image_path: Path) -> np.ndarray:
    """Load the RGB bands from an aerial raster image."""

    with rasterio.open(image_path) as src:

        # Ensure the required RGB bands are available.
        if src.count < max(RGB_BANDS):
            raise ValueError("Image does not contain enough bands")

        image = src.read(RGB_BANDS)

    return image


def normalize_rgb(image: np.ndarray) -> np.ndarray:
    """Standardize an RGB image using pretrained model statistics."""

    expected_shape = (IN_CHANNELS, *IMAGE_SIZE)

    # Validate channel order and spatial dimensions.
    if image.shape != expected_shape:
        raise ValueError(
            f"Expected shape {expected_shape}, "
            f"received {image.shape}"
        )

    # The pretrained model expects original 8-bit RGB values.
    if image.dtype != np.uint8:
        raise ValueError(
            f"Expected uint8 image, received {image.dtype}"
        )

    # Convert pixel values to float32 without dividing by 255.
    image = image.astype(np.float32)

    # Reshape statistics for channel-wise broadcasting.
    mean = np.asarray(
        RGB_MEAN, dtype=np.float32
    ).reshape(IN_CHANNELS, 1, 1)

    std = np.asarray(
        RGB_STD, dtype=np.float32
    ).reshape(IN_CHANNELS, 1, 1)

    # Apply pretrained model normalization.
    normalized = (image - mean) / std

    return normalized


def preprocess_image(image_path: Path) -> np.ndarray:
    """Load and normalize an aerial RGB image."""

    image = load_rgb_image(image_path)

    return normalize_rgb(image)

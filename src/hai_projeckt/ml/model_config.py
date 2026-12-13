
"""Shared configuration for the pretrained terrain segmentation model."""

from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES


# --------------------------------------------------
# Model architecture
# --------------------------------------------------

MODEL_ARCHITECTURE = "Unet"
ENCODER_NAME = "resnet34"

# RGB input channels
IN_CHANNELS = 3

# Input image dimensions (height, width)
IMAGE_SIZE = (512, 512)

# Preserve the complete terrain class space
NUM_CLASSES = len(TERRAIN_CLASSES)

# Undefined reference pixels are excluded from evaluation
# and training loss.
IGNORE_INDEX = 18


# --------------------------------------------------
# Pretrained checkpoint configuration
# --------------------------------------------------

MODEL_REPO_ID = "IGNF/FLAIR-INC_rgb_15cl_resnet34-unet"

MODEL_FILENAME = (
    "FLAIR-INC_rgb_15cl_resnet34-unet_weights.pth"
)

MODEL_REVISION = "d8a81bc"

# SHA-256 digest recorded during notebook validation
MODEL_SHA256 = (
    "d0033871116361360fa6d2024cc4425a01858afdff1bef2ed1d35514cd48a015"
)


# --------------------------------------------------
# RGB preprocessing configuration
# --------------------------------------------------

# Rasterio uses one-based band indices.
RGB_BANDS = (1, 2, 3)

# Normalization statistics for original 8-bit RGB values
RGB_MEAN = (105.08, 110.87, 101.82)
RGB_STD = (52.17, 45.38, 44.00)


# --------------------------------------------------
# Configuration validation
# --------------------------------------------------

if __name__ == "__main__":

    assert IN_CHANNELS == len(RGB_BANDS)
    assert IN_CHANNELS == len(RGB_MEAN)
    assert IN_CHANNELS == len(RGB_STD)

    assert all(std > 0 for std in RGB_STD)

    assert NUM_CLASSES == 19
    assert IGNORE_INDEX in TERRAIN_CLASSES

    assert len(MODEL_SHA256) == 64
    assert all(
        char in "0123456789abcdef"
        for char in MODEL_SHA256
    )

    print("Architecture:", MODEL_ARCHITECTURE)
    print("Encoder:", ENCODER_NAME)
    print("Input channels:", IN_CHANNELS)
    print("Image size:", IMAGE_SIZE)
    print("Output channels:", NUM_CLASSES)
    print("Ignore index:", IGNORE_INDEX)
    print("RGB bands:", RGB_BANDS)
    print("RGB mean:", RGB_MEAN)
    print("RGB std:", RGB_STD)
    print("Model repository:", MODEL_REPO_ID)
    print("Model revision:", MODEL_REVISION)
    print("Model configuration validation: Passed")

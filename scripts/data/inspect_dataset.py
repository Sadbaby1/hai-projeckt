# Import required libraries
from pathlib import Path
import rasterio
import numpy as np

from hai_projeckt.ml.config import DATASET_ROOT

# Define the root directory of the FLAIR-HUB dataset
# ROOT = Path("C:/Anoir/HV/Master/MAI602/FLAIR-HUB_TOY")
ROOT = DATASET_ROOT

# Locate the first aerial image (.tif) in the selected subfolder
image_path = next((ROOT / "D006-2020_AERIAL_RGBI" / "FF-S1-14").glob("*.tif"))

# Locate the corresponding ground-truth segmentation mask
mask_path = next((ROOT / "D006-2020_AERIAL_LABEL-COSIA" / "FF-S1-14").glob("*.tif"))

# Open and inspect the aerial image
with rasterio.open(image_path) as src:
    # Read all spectral channels into a NumPy array
    image = src.read()

    # Display dimensions: (channels, height, width)
    print("Image shape:", image.shape)

    # Display the numerical data type of the pixels
    print("Image data type:", image.dtype)

    # Display the spatial resolution of each pixel
    print("Resolution:", src.res)


# Open and inspect the ground-truth segmentation mask
with rasterio.open(mask_path) as src:
    # Read the first band containing terrain class labels
    mask = src.read(1)

    # Display dimensions: (height, width)
    print("Mask shape:", mask.shape)

    # Display the numerical data type of the labels
    print("Mask data type:", mask.dtype)

    # Identify all unique terrain class IDs in the mask
    print("Class IDs:", np.unique(mask))

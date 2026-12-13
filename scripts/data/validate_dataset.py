from pathlib import Path
import rasterio
import numpy as np
from hai_projeckt.ml.config import DATASET_ROOT

from scripts.data.dataset_loader import find_image_mask_pairs
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES


def validate_dataset(root: Path):
    """Validate image-mask pairs before model training."""

    pairs, missing_masks = find_image_mask_pairs(root)

    valid_pairs = 0
    errors = []

    for image_path, mask_path in pairs:
        try:
            with rasterio.open(image_path) as image:
                with rasterio.open(mask_path) as mask:
                    # Check spatial dimensions
                    if image.shape != mask.shape:
                        raise ValueError("Dimension mismatch")

                    # Check image channel count
                    if image.count != 4:
                        raise ValueError("Expected 4 image channels")

                    # Check mask channel count
                    if mask.count != 1:
                        raise ValueError("Expected 1 mask channel")

                    # Check coordinate reference systems
                    if image.crs is None or image.crs != mask.crs:
                        raise ValueError("Missing or mismatched CRS")

                    # Check geographical alignment
                    if not image.transform.almost_equals(mask.transform):
                        raise ValueError("Geospatial alignment mismatch")

                    # Read image to detect unreadable pixel data
                    image.read()

                    # Check terrain class IDs
                    class_ids = np.unique(mask.read(1))
                    unknown_ids = set(class_ids) - set(TERRAIN_CLASSES)

                    if unknown_ids:
                        raise ValueError(f"Unknown class IDs: {unknown_ids}")

            valid_pairs += 1

        except Exception as error:
            errors.append((image_path.name, str(error)))

    # Display validation summary
    print("\n--- Dataset Validation ---")
    print("Matched pairs:", len(pairs))
    print("Valid pairs:", valid_pairs)
    print("Invalid pairs:", len(errors))
    print("Missing masks:", len(missing_masks))

    # Display detected errors
    for filename, error in errors:
        print(f"\n{filename}: {error}")


if __name__ == "__main__":
    # ROOT = Path("C:/Anoir/HV/Master/MAI602/FLAIR-HUB_TOY")
    ROOT = DATASET_ROOT
    validate_dataset(ROOT)

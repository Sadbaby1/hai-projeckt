from pathlib import Path

from hai_projeckt.ml.config import DATASET_ROOT


def find_image_mask_pairs(root: Path):
    """Discover and match aerial images with their masks."""

    pairs = []
    missing_masks = []

    # Find all aerial image folders across geographical regions
    for image_dir in sorted(root.glob("*_AERIAL_RGBI")):
        # Find all TIFF images, including nested subfolders
        for image_path in sorted(image_dir.rglob("*.tif")):
            # Construct the corresponding mask path
            relative_path = image_path.relative_to(root)

            mask_path = root / str(relative_path).replace(
                "AERIAL_RGBI", "AERIAL_LABEL-COSIA"
            )

            # Check whether the corresponding mask exists
            if mask_path.is_file():
                pairs.append((image_path, mask_path))
            else:
                missing_masks.append(image_path)

    return pairs, missing_masks


# Test the function when running this script directly
if __name__ == "__main__":
    # ROOT = Path("C:/Anoir/HV/Master/MAI602/FLAIR-HUB_TOY")
    ROOT = DATASET_ROOT

    pairs, missing_masks = find_image_mask_pairs(ROOT)

    print("Matched pairs:", len(pairs))
    print("Missing masks:", len(missing_masks))

    # Display the first three matched pairs
    for image_path, mask_path in pairs[:3]:
        print("\nImage:", image_path.name)
        print("Mask: ", mask_path.name)

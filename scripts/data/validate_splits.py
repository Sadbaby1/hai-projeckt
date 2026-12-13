from pathlib import Path
from itertools import combinations
import json

from hai_projeckt.ml.config import (
    DATASET_ROOT,
    SPLITS_PATH,
    DOCS_DIR,
)

from scripts.data.dataset_loader import find_image_mask_pairs


def validate_splits(root: Path):
    """Validate saved dataset splits and geographical separation."""

    # Load the existing dataset splits.
    with SPLITS_PATH.open("r", encoding="utf-8") as file:
        splits = json.load(file)

    expected_splits = {"train", "validation", "test"}

    if set(splits) != expected_splits:
        raise ValueError("Unexpected dataset split names.")

    # Discover all available image-mask pairs.
    pairs, missing_masks = find_image_mask_pairs(root)

    expected_pairs = {
        (
            image.relative_to(root).as_posix(),
            mask.relative_to(root).as_posix(),
        )
        for image, mask in pairs
    }

    # Initialize validation containers.
    split_images = {}
    split_groups = {}
    observed_pairs = set()
    observed_images = set()
    observed_masks = set()
    errors = []

    if missing_masks:
        errors.append("The dataset contains missing masks.")

    print("\n--- Dataset Split Validation ---")

    for split_name, samples in splits.items():

        images = set()
        groups = set()

        for sample in samples:
            image = Path(sample["image"]).as_posix()
            mask = Path(sample["mask"]).as_posix()

            # Check that both files exist.
            if not (root / image).is_file():
                errors.append(f"Missing image: {image}")

            if not (root / mask).is_file():
                errors.append(f"Missing mask: {mask}")

            # Detect duplicate images and masks across all subsets.
            if image in observed_images:
                errors.append(f"Duplicate image: {image}")

            if mask in observed_masks:
                errors.append(f"Duplicate mask: {mask}")

            observed_images.add(image)
            observed_masks.add(mask)
            observed_pairs.add((image, mask))

            images.add(image)

            # Reconstruct the original geographical group.
            relative_path = Path(image)

            region = relative_path.parts[0]
            tile = relative_path.parts[1]

            groups.add(f"{region}/{tile}")

        split_images[split_name] = images
        split_groups[split_name] = groups

        print(
            f"{split_name}: "
            f"{len(samples)} images, "
            f"{len(groups)} geographical groups"
        )

    # Check geographical overlap between every pair of subsets.
    print("\n--- Geographical Group Overlap ---")

    overlap_results = {}

    for first, second in combinations(splits, 2):

        overlap = split_groups[first] & split_groups[second]

        comparison = f"{first} vs {second}"
        overlap_results[comparison] = len(overlap)

        print(f"{comparison}: {len(overlap)} overlapping groups")

        if overlap:
            errors.append(f"Geographical overlap: {comparison}")

    # Check that every discovered pair belongs to a subset.
    missing_pairs = expected_pairs - observed_pairs
    unexpected_pairs = observed_pairs - expected_pairs

    if missing_pairs:
        errors.append(f"Unassigned pairs: {len(missing_pairs)}")

    if unexpected_pairs:
        errors.append(f"Unexpected pairs: {len(unexpected_pairs)}")

    all_groups = set().union(*split_groups.values())

    # Prepare the validation summary.
    results = {
        "total_dataset_pairs": len(expected_pairs),
        "total_assigned_pairs": len(observed_pairs),
        "total_geographical_groups": len(all_groups),
        "missing_pairs": len(missing_pairs),
        "unexpected_pairs": len(unexpected_pairs),
        "splits": {
            name: {
                "image_count": len(split_images[name]),
                "group_count": len(split_groups[name]),
            }
            for name in splits
        },
        "group_overlap": overlap_results,
        "errors": errors,
        "validation_passed": not errors,
    }

    # Save permanent validation evidence.
    output_dir = DOCS_DIR / "data"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / "split_validation.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    # Display the final validation summary.
    print("\n--- Validation Summary ---")
    print("Total dataset pairs:", len(expected_pairs))
    print("Total assigned pairs:", len(observed_pairs))
    print("Geographical groups:", len(all_groups))
    print("Missing pairs:", len(missing_pairs))
    print("Unexpected pairs:", len(unexpected_pairs))
    print("Validation errors:", len(errors))
    print("Validation passed:", not errors)
    print("Results saved to:", output_path)

    if errors:
        raise ValueError("\n".join(errors))

    return results


if __name__ == "__main__":
    validate_splits(DATASET_ROOT)
from pathlib import Path
import json

from sklearn.model_selection import GroupShuffleSplit

from hai_projeckt.ml.config import DATASET_ROOT, SPLITS_PATH
from scripts.data.dataset_loader import find_image_mask_pairs


def split_dataset(root: Path):
    """Split the dataset while keeping geographical tiles together."""

    pairs, _ = find_image_mask_pairs(root)

    # Identify each geographical group using region and tile
    groups = []

    for image_path, _ in pairs:
        relative_path = image_path.relative_to(root)

        region = relative_path.parts[0]
        tile = relative_path.parts[1]

        groups.append(f"{region}/{tile}")

    # First split: 70% training, 30% remaining groups
    first_split = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)

    train_idx, remaining_idx = next(first_split.split(pairs, groups=groups))

    # Extract the remaining pairs and geographical groups
    remaining_pairs = [pairs[i] for i in remaining_idx]
    remaining_groups = [groups[i] for i in remaining_idx]

    # Second split: divide remaining groups equally
    second_split = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)

    val_idx, test_idx = next(
        second_split.split(remaining_pairs, groups=remaining_groups)
    )

    # Create the three dataset subsets
    splits = {
        "train": [pairs[i] for i in train_idx],
        "validation": [remaining_pairs[i] for i in val_idx],
        "test": [remaining_pairs[i] for i in test_idx],
    }

    # Verify that no geographical group crosses subsets
    train_groups = {groups[i] for i in train_idx}
    val_groups = {remaining_groups[i] for i in val_idx}
    test_groups = {remaining_groups[i] for i in test_idx}

    assert train_groups.isdisjoint(val_groups)
    assert train_groups.isdisjoint(test_groups)
    assert val_groups.isdisjoint(test_groups)

    # Display splitting results
    print("\n--- Dataset Split ---")

    for name, subset in splits.items():
        percentage = len(subset) / len(pairs) * 100

        print(f"{name}: {len(subset)} images ({percentage:.2f}%)")

    print("Total images:", len(pairs))
    print("Geographical groups:", len(set(groups)))
    print("Group overlap: None")

    # Convert paths to portable, relative strings
    split_data = {
        name: [
            {
                "image": image.relative_to(root).as_posix(),
                "mask": mask.relative_to(root).as_posix(),
            }
            for image, mask in subset
        ]
        for name, subset in splits.items()
    }

    # Save the split for reproducible experiments
    output_path = SPLITS_PATH

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(split_data, file, indent=4)

    print("Dataset split saved to:", output_path)


if __name__ == "__main__":
    ROOT = DATASET_ROOT
    split_dataset(ROOT)

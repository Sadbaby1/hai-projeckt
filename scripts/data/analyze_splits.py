from pathlib import Path
import json
import numpy as np
import rasterio
import matplotlib.pyplot as plt

from hai_projeckt.ml.config import DATASET_ROOT, SPLITS_PATH, DOCS_DIR
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES


def analyze_splits(root: Path):
    """Compare terrain class distributions across dataset subsets."""

    # Load the previously generated dataset split
    with SPLITS_PATH.open("r", encoding="utf-8") as file:
        splits = json.load(file)

    distributions = {}

    for split_name, pairs in splits.items():
        # Initialize pixel counters for each terrain class
        pixel_counts = {class_id: 0 for class_id in TERRAIN_CLASSES}

        # Read all masks belonging to this subset
        for pair in pairs:
            mask_path = root / pair["mask"]

            with rasterio.open(mask_path) as src:
                mask = src.read(1)

            class_ids, counts = np.unique(mask, return_counts=True)

            for class_id, count in zip(class_ids, counts):
                pixel_counts[class_id] += int(count)

        # Calculate class percentages
        total_pixels = sum(pixel_counts.values())

        distributions[split_name] = {
            class_id: count / total_pixels * 100
            for class_id, count in pixel_counts.items()
        }

    # Display class distribution comparison
    print("\n--- Class Distribution Across Splits ---")

    print(f"{'Class':24} | {'Train':>8} | {'Val':>8} | {'Test':>8}")

    print("-" * 59)

    for class_id, (name, _) in TERRAIN_CLASSES.items():
        train = distributions["train"][class_id]
        val = distributions["validation"][class_id]
        test = distributions["test"][class_id]

        print(f"{name:24} | {train:7.2f}% | {val:7.2f}% | {test:7.2f}%")

    # Identify missing classes in each subset
    print("\n--- Missing Classes ---")

    for split_name, distribution in distributions.items():
        missing = [
            TERRAIN_CLASSES[class_id][0]
            for class_id, percentage in distribution.items()
            if percentage == 0
        ]

        print(f"{split_name}: {missing or 'None'}")

    # Identify evaluation classes absent from training
    print("\n--- Unseen Evaluation Classes ---")

    for split_name in ["validation", "test"]:
        unseen = [
            TERRAIN_CLASSES[class_id][0]
            for class_id in TERRAIN_CLASSES
            if distributions["train"][class_id] == 0
            and distributions[split_name][class_id] > 0
        ]

        print(f"{split_name}: {unseen or 'None'}")

        # Create directories for research documentation.
    figures_dir = DOCS_DIR / "figures"
    data_dir = DOCS_DIR / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Define a consistent split order and colour scheme.
    split_names = ["train", "validation", "test"]

    colors = {
        "train": "#2563eb",
        "validation": "#0d9488",
        "test": "#d97706",
    }

    # Calculate the number of images in each subset.
    split_sizes = {
        name: len(splits[name])
        for name in split_names
    }

    total_images = sum(split_sizes.values())

    # 1. Visualize dataset split sizes.
    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        [name.capitalize() for name in split_names],
        [split_sizes[name] for name in split_names],
        color=[colors[name] for name in split_names],
        edgecolor="black",
    )

    # Display image counts and percentages above each bar.
    labels = [
        f"{split_sizes[name]} ({split_sizes[name] / total_images:.1%})"
        for name in split_names
    ]

    ax.bar_label(bars, labels=labels, padding=5)
    ax.set_ylim(0, max(split_sizes.values()) * 1.15)
    ax.set_ylabel("Number of images")
    ax.set_title("Geographical Dataset Split Sizes")

    fig.tight_layout()

    fig.savefig(
        figures_dir / "split_size_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    # 2. Compare terrain class distributions across subsets.
    class_ids = list(TERRAIN_CLASSES)
    names = [TERRAIN_CLASSES[i][0] for i in class_ids]

    positions = np.arange(len(names))
    width = 0.25

    fig2, ax2 = plt.subplots(figsize=(13, 9))

    for i, split_name in enumerate(split_names):
        ax2.barh(
            positions + (i - 1) * width,
            [distributions[split_name][j] for j in class_ids],
            height=width,
            label=split_name.capitalize(),
            color=colors[split_name],
        )

    ax2.set_yticks(positions, names)
    ax2.set_xlabel("Percentage of subset pixels (%)")
    ax2.set_title("Terrain Class Distribution Across Dataset Splits")
    ax2.invert_yaxis()
    ax2.legend()

    fig2.tight_layout()

    fig2.savefig(
        figures_dir / "split_class_distribution.png",
        dpi=300,
        bbox_inches="tight",
    )

    # 3. Preserve numerical results for reproducibility.
    results = {
        "dataset": "FLAIR-HUB Toy",
        "total_images": total_images,
        "splits": {},
    }

    for split_name in split_names:
        distribution = distributions[split_name]

        results["splits"][split_name] = {
            "image_count": split_sizes[split_name],
            "image_percentage": (
                split_sizes[split_name] / total_images * 100
            ),
            "missing_classes": [
                TERRAIN_CLASSES[i][0]
                for i in class_ids
                if distribution[i] == 0
            ],
            "classes": [
                {
                    "class_id": int(i),
                    "name": TERRAIN_CLASSES[i][0],
                    "pixel_percentage": float(distribution[i]),
                }
                for i in class_ids
            ],
        }

    # Record evaluation classes not represented in training.
    results["unseen_evaluation_classes"] = {
        split_name: [
            TERRAIN_CLASSES[i][0]
            for i in class_ids
            if distributions["train"][i] == 0
            and distributions[split_name][i] > 0
        ]
        for split_name in ["validation", "test"]
    }

    # Save the analysis results as JSON.
    output_path = data_dir / "split_distribution.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n--- Saved Results ---")
    print("Split sizes:", figures_dir / "split_size_distribution.png")
    print("Class distributions:", figures_dir / "split_class_distribution.png")
    print("Numerical results:", output_path)

    # Display figures and release resources.
    plt.show()
    plt.close("all")


if __name__ == "__main__":
    # ROOT = Path("C:/Anoir/HV/Master/MAI602/FLAIR-HUB_TOY")
    ROOT = DATASET_ROOT
    analyze_splits(ROOT)

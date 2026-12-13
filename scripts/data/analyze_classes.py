from pathlib import Path
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import json
from hai_projeckt.ml.config import DOCS_DIR

from hai_projeckt.ml.config import DATASET_ROOT
from scripts.data.dataset_loader import find_image_mask_pairs
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES


def analyze_classes(root: Path):
    """Analyze terrain class distribution across the dataset."""

    pairs, _ = find_image_mask_pairs(root)

    # Initialize pixel and image counters for each terrain class
    pixel_counts = {class_id: 0 for class_id in TERRAIN_CLASSES}
    image_counts = {class_id: 0 for class_id in TERRAIN_CLASSES}

    # Read each segmentation mask
    for _, mask_path in pairs:
        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        # Count pixels belonging to each class
        class_ids, counts = np.unique(mask, return_counts=True)

        for class_id, count in zip(class_ids, counts):
            pixel_counts[class_id] += int(count)
            image_counts[class_id] += 1

    # Calculate the total number of pixels
    total_pixels = sum(pixel_counts.values())

    if total_pixels == 0:
        raise ValueError("No mask pixels found.")

    # Calculate each class percentage
    percentages = {
        class_id: count / total_pixels * 100 for class_id, count in pixel_counts.items()
    }

    # Display the distribution summary
    print("\n--- Terrain Class Distribution ---")
    print("Total images:", len(pairs))
    print("Total pixels:", total_pixels)

    for class_id, (name, _) in TERRAIN_CLASSES.items():
        print(
            f"{class_id:2} | {name:22} | "
            f"{percentages[class_id]:6.2f}% | "
            f"Images: {image_counts[class_id]}"
        )

    # Prepare chart labels and official class colours
        # Create directories for research documentation.
    figures_dir = DOCS_DIR / "figures"
    data_dir = DOCS_DIR / "data"

    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Prepare chart labels and official terrain colours.
    class_ids = list(TERRAIN_CLASSES)
    names = [TERRAIN_CLASSES[i][0] for i in class_ids]
    colors = [TERRAIN_CLASSES[i][1] for i in class_ids]

    # 1. Visualize pixel-level class distribution.
    fig, ax = plt.subplots(figsize=(12, 8))

    ax.barh(
        names,
        [percentages[i] for i in class_ids],
        color=colors,
        edgecolor="black"
    )

    ax.set_xlabel("Percentage of dataset pixels (%)")
    ax.set_title("Terrain Class Distribution — FLAIR-HUB Toy")
    ax.invert_yaxis()

    fig.tight_layout()
    fig.savefig(
        figures_dir / "class_pixel_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    # 2. Visualize image-level class distribution.
    fig2, ax2 = plt.subplots(figsize=(12, 8))

    ax2.barh(
        names,
        [image_counts[i] for i in class_ids],
        color=colors,
        edgecolor="black"
    )

    ax2.set_xlabel("Number of images containing the class")
    ax2.set_title("Terrain Class Occurrence — FLAIR-HUB Toy")
    ax2.invert_yaxis()

    fig2.tight_layout()
    fig2.savefig(
        figures_dir / "class_image_distribution.png",
        dpi=300,
        bbox_inches="tight"
    )

    # 3. Preserve numerical results for reproducibility.
    results = {
        "dataset": "FLAIR-HUB Toy",
        "total_images": len(pairs),
        "total_pixels": int(total_pixels),
        "classes": [
            {
                "class_id": int(class_id),
                "name": TERRAIN_CLASSES[class_id][0],
                "color": TERRAIN_CLASSES[class_id][1],
                "pixel_count": int(pixel_counts[class_id]),
                "pixel_percentage": float(percentages[class_id]),
                "image_count": int(image_counts[class_id])
            }
            for class_id in class_ids
        ]
    }

    output_path = data_dir / "class_distribution.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, allow_nan=False)

    print("\n--- Saved Results ---")
    print("Pixel distribution:", figures_dir / "class_pixel_distribution.png")
    print("Image distribution:", figures_dir / "class_image_distribution.png")
    print("Numerical results:", output_path)

    # Display figures and release resources.
    plt.show()
    plt.close("all")


if __name__ == "__main__":
    #ROOT = Path("C:/Anoir/HV/Master/MAI602/FLAIR-HUB_TOY")
    ROOT = DATASET_ROOT
    analyze_classes(ROOT)

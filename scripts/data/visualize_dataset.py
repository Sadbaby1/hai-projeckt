import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from hai_projeckt.ml.config import DOCS_DIR
from scripts.data.inspect_dataset import image, mask
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES

# Extract RGB channels and rearrange image dimensions
rgb = image[:3].transpose(1, 2, 0)

# Identify the terrain classes present in the mask
class_ids = np.unique(mask)

# Check for unknown class IDs
unknown_ids = set(class_ids) - set(TERRAIN_CLASSES)

if unknown_ids:
    raise ValueError(f"Unknown class IDs: {unknown_ids}")

# Create a fixed colour map using official terrain colours
colors = [color for name, color in TERRAIN_CLASSES.values()]
cmap = ListedColormap(colors)

# Ensure each integer class ID maps to exactly one colour
norm = BoundaryNorm(np.arange(len(TERRAIN_CLASSES) + 1) - 0.5, cmap.N)

# Create side-by-side visualisations
fig, ax = plt.subplots(1, 2, figsize=(12, 6))

# Display the original aerial image
ax[0].imshow(rgb)
ax[0].set_title("Original aerial image")
ax[0].axis("off")

# Display the ground-truth segmentation mask
ax[1].imshow(mask, cmap=cmap, norm=norm, interpolation="nearest")
ax[1].set_title("Ground-truth mask")
ax[1].axis("off")

# Create legend entries only for classes present in the mask
legend_items = [
    Patch(
        facecolor=TERRAIN_CLASSES[class_id][1],
        edgecolor="black",
        label=f"{class_id}: {TERRAIN_CLASSES[class_id][0]}",
    )
    for class_id in class_ids
]

# Display the terrain class legend
ax[1].legend(handles=legend_items, loc="upper center", bbox_to_anchor=(0.5, -0.02))

# Create a directory for documentation figures.
output_dir = DOCS_DIR / "figures"
output_dir.mkdir(parents=True, exist_ok=True)

# Define the output file.
output_path = output_dir / "dataset_visualization.png"

# Adjust the layout and save a high-resolution figure.
plt.tight_layout()
fig.savefig(output_path, dpi=300, bbox_inches="tight")

print(f"Visualization saved to: {output_path}")

# Display the figure and release resources afterward.
plt.show()
plt.close(fig)

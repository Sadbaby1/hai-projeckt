"""Dataset for pretrained terrain segmentation."""

import json
from pathlib import Path

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from hai_projeckt.ml.config import DATASET_ROOT, SPLITS_PATH
from hai_projeckt.ml.model_config import IN_CHANNELS, IMAGE_SIZE, NUM_CLASSES
from hai_projeckt.ml.preprocessing import preprocess_image


class TerrainDataset(Dataset):
    """PyTorch dataset for aerial terrain segmentation."""

    def __init__(self, split="train", root=DATASET_ROOT, splits_path=SPLITS_PATH):
        self.root = Path(root)
        self.split = split

        # Validate the requested dataset split.
        if split not in ("train", "validation", "test"):
            raise ValueError(f"Invalid dataset split: {split}")

        # Preserve the existing geographical dataset splits.
        with Path(splits_path).open("r", encoding="utf-8") as file:
            splits = json.load(file)
        self.samples = splits[split]

    def __len__(self):
        """Return the number of samples."""
        return len(self.samples)

    def __getitem__(self, index):
        """Load a normalized RGB image and its terrain mask."""
        sample = self.samples[index]
        image_path = self.root / sample["image"]
        mask_path = self.root / sample["mask"]

        # Use the same RGB preprocessing as inference.
        image = preprocess_image(image_path)

        # Read the original single-band segmentation mask.
        with rasterio.open(mask_path) as src:
            if src.count != 1:
                raise ValueError(f"Expected a single-band mask: {mask_path}")
            mask = src.read(1)

        # Validate mask dimensions, integer dtype and class IDs.
        if mask.shape != IMAGE_SIZE:
            raise ValueError(f"Invalid mask shape {mask.shape}: {mask_path}")
        if not np.issubdtype(mask.dtype, np.integer):
            raise ValueError(f"Invalid mask dtype {mask.dtype}: {mask_path}")
        if mask.min() < 0 or mask.max() >= NUM_CLASSES:
            raise ValueError(f"Invalid terrain class IDs: {mask_path}")

        # Preserve the original CoSIA class IDs.
        return torch.from_numpy(image), torch.from_numpy(mask.astype(np.int64))


if __name__ == "__main__":
    # Inspect one sample from each geographical split.
    for split in ("train", "validation", "test"):
        dataset = TerrainDataset(split=split)
        image, mask = dataset[0]

        print(f"\n--- {split.upper()} ---")
        print("Dataset size:", len(dataset))
        print("Image shape:", image.shape)
        print("Image dtype:", image.dtype)
        print("Image min:", image.min().item())
        print("Image max:", image.max().item())
        print("Mask shape:", mask.shape)
        print("Mask dtype:", mask.dtype)
        print("Mask class IDs:", torch.unique(mask).tolist())

        # Standardized RGB values are not restricted to [0, 1].
        assert image.shape == (IN_CHANNELS, *IMAGE_SIZE)
        assert image.dtype == torch.float32
        assert torch.isfinite(image).all()
        assert mask.shape == IMAGE_SIZE
        assert mask.dtype == torch.int64
        assert mask.min().item() >= 0
        assert mask.max().item() < NUM_CLASSES
        print("Sample validation: Passed")

    print("\nDataset preprocessing validation: Passed")

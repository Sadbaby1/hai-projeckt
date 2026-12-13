import torch
from torch.utils.data import DataLoader

from training.terrain_dataset import TerrainDataset
from training.model_config import BATCH_SIZE, NUM_WORKERS, RANDOM_SEED, IN_CHANNELS, IMAGE_SIZE, NUM_CLASSES


def create_dataloaders(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS):
    """Create training, validation and testing DataLoaders."""

    if batch_size < 1 or num_workers < 0:
        raise ValueError("Invalid DataLoader configuration.")

    # Initialize the existing dataset splits
    train_dataset = TerrainDataset(split="train")
    val_dataset = TerrainDataset(split="validation")
    test_dataset = TerrainDataset(split="test")

    # Enable pinned memory when CUDA is available
    pin_memory = torch.cuda.is_available()

    # Training DataLoader: shuffle samples during training
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_SEED),
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Validation DataLoader: preserve sample order
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    # Test DataLoader: preserve sample order
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # Create the three DataLoaders
    train_loader, val_loader, test_loader = create_dataloaders()

    print("--- DataLoader Sizes ---")
    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    # Retrieve the first training batch
    images, masks = next(iter(train_loader))

    print("\n--- Batch Inspection ---")
    print("Image batch shape:", images.shape)
    print("Image dtype:", images.dtype)
    print("Image min:", images.min().item())
    print("Image max:", images.max().item())

    print("Mask batch shape:", masks.shape)
    print("Mask dtype:", masks.dtype)
    print("Mask class IDs:", torch.unique(masks).tolist())

    # Validate batch dimensions and data types
    assert images.shape == (len(images), IN_CHANNELS, *IMAGE_SIZE)
    assert masks.shape == (len(images), *IMAGE_SIZE)
    assert images.dtype == torch.float32
    assert masks.dtype == torch.int64

    # Validate normalized image values
    assert torch.isfinite(images).all()

    # Validate mask class IDs
    assert masks.min().item() >= 0
    assert masks.max().item() < NUM_CLASSES

    print("\nDataLoader checks passed!")

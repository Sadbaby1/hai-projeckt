"""Model construction and pretrained checkpoint loading."""

import hashlib
from collections.abc import Mapping
from pathlib import Path

import torch
import segmentation_models_pytorch as smp
from huggingface_hub import hf_hub_download

from hai_projeckt.ml.config import MODELS_DIR

from hai_projeckt.ml.model_config import (
    MODEL_ARCHITECTURE,
    ENCODER_NAME,
    IN_CHANNELS,
    NUM_CLASSES,
    MODEL_REPO_ID,
    MODEL_FILENAME,
    MODEL_REVISION,
    MODEL_SHA256,
)


def create_model() -> torch.nn.Module:
    """Construct the terrain segmentation model."""

    # Ensure the configured architecture is supported.
    if MODEL_ARCHITECTURE != "Unet":
        raise ValueError(
            f"Unsupported architecture: {MODEL_ARCHITECTURE}"
        )

    # Construct the architecture without downloading
    # ImageNet encoder weights.
    model = smp.Unet(
        encoder_name=ENCODER_NAME,
        encoder_weights=None,
        in_channels=IN_CHANNELS,
        classes=NUM_CLASSES,
        activation=None,
    )

    return model


def verify_checkpoint(checkpoint_path: Path) -> str:
    """Verify the pretrained checkpoint using SHA-256."""

    checkpoint_path = Path(checkpoint_path)

    # Ensure the checkpoint exists.
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    # Calculate the file's SHA-256 fingerprint.
    with checkpoint_path.open("rb") as file:
        actual_hash = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    # Reject unexpected or corrupted checkpoint files.
    if actual_hash != MODEL_SHA256:
        raise ValueError(
            "Checkpoint SHA-256 verification failed.\n"
            f"Expected: {MODEL_SHA256}\n"
            f"Received: {actual_hash}"
        )

    return actual_hash


def download_pretrained_checkpoint(
    destination: Path | None = None,
) -> Path:
    """Acquire and verify the pretrained IGN checkpoint."""

    # Use the project's pretrained model directory by default.
    if destination is None:
        destination = MODELS_DIR / "pretrained"

    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)

    checkpoint_path = destination / MODEL_FILENAME

    # Reuse an existing checkpoint after verification.
    if checkpoint_path.is_file():
        verify_checkpoint(checkpoint_path)
        return checkpoint_path

    # Download the configured checkpoint revision.
    downloaded_path = hf_hub_download(
        repo_id=MODEL_REPO_ID,
        filename=MODEL_FILENAME,
        revision=MODEL_REVISION,
        local_dir=destination,
    )

    checkpoint_path = Path(downloaded_path)

    # Verify the downloaded file before returning it.
    verify_checkpoint(checkpoint_path)

    return checkpoint_path


def extract_pretrained_state_dict(
    checkpoint_path: Path,
) -> dict[str, torch.Tensor]:
    """Extract model weights from the original IGN checkpoint."""

    # Verify checkpoint integrity before deserialization.
    verify_checkpoint(checkpoint_path)

    # Load weights safely onto the CPU.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    if not isinstance(checkpoint, Mapping):
        raise TypeError("Expected a checkpoint state dictionary")

    prefix = "model.seg_model."
    state_dict = {}

    for key, value in checkpoint.items():

        # Remove the original model wrapper prefix.
        normalized_key = key.removeprefix(prefix)

        # Exclude the original training loss weights.
        if normalized_key == "criterion.weight":
            continue

        # Prevent accidental key collisions.
        if normalized_key in state_dict:
            raise ValueError(
                f"Duplicate checkpoint key: {normalized_key}"
            )

        if not isinstance(value, torch.Tensor):
            raise TypeError(
                f"Expected tensor for key: {normalized_key}"
            )

        state_dict[normalized_key] = value

    return state_dict


def inspect_checkpoint_compatibility(
    model: torch.nn.Module,
    state_dict: dict[str, torch.Tensor],
) -> dict:
    """Compare checkpoint keys and tensor shapes with the model."""

    model_state = model.state_dict()

    model_keys = set(model_state)
    checkpoint_keys = set(state_dict)

    # Identify missing and unexpected parameters.
    missing_keys = sorted(model_keys - checkpoint_keys)
    unexpected_keys = sorted(checkpoint_keys - model_keys)

    # Identify parameters with matching names.
    shared_keys = model_keys & checkpoint_keys

    # Compare tensor dimensions.
    shape_mismatches = []

    for key in sorted(shared_keys):

        if model_state[key].shape != state_dict[key].shape:
            shape_mismatches.append({
                "key": key,
                "expected": tuple(model_state[key].shape),
                "received": tuple(state_dict[key].shape),
            })

    # Determine whether the checkpoint is compatible.
    compatible = not (
        missing_keys
        or unexpected_keys
        or shape_mismatches
    )

    return {
        "model_entries": len(model_state),
        "checkpoint_entries": len(state_dict),
        "matching_entries": (
            len(shared_keys) - len(shape_mismatches)
        ),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatches": shape_mismatches,
        "compatible": compatible,
    }


def load_pretrained_model(
    checkpoint_path: Path | None = None,
    device: str | torch.device = "cpu",
) -> torch.nn.Module:
    """Construct and load the verified pretrained IGN model."""

    # Download the checkpoint if no explicit path is provided.
    if checkpoint_path is None:
        checkpoint_path = download_pretrained_checkpoint()

    # Construct the model architecture on the CPU.
    model = create_model()

    # Verify and extract pretrained model weights.
    state_dict = extract_pretrained_state_dict(
        checkpoint_path
    )

    # Inspect checkpoint compatibility before loading.
    compatibility = inspect_checkpoint_compatibility(
        model,
        state_dict,
    )

    if not compatibility["compatible"]:
        raise RuntimeError(
            "Pretrained checkpoint is incompatible "
            "with the model architecture.\n"
            f"Missing keys: {compatibility['missing_keys']}\n"
            f"Unexpected keys: {compatibility['unexpected_keys']}\n"
            f"Shape mismatches: {compatibility['shape_mismatches']}"
        )

    # Require an exact match between checkpoint and model.
    model.load_state_dict(
        state_dict,
        strict=True,
    )

    # Move the initialized model to the requested device.
    model = model.to(device)

    # Disable training-specific behavior by default.
    model.eval()

    return model

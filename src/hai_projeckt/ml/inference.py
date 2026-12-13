
"""Reusable terrain segmentation inference functions."""

from pathlib import Path

import numpy as np
import torch

from hai_projeckt.ml.model_config import (
    IN_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
)

from hai_projeckt.ml.preprocessing import preprocess_image

from hai_projeckt.ml.class_mapping import (
    INACTIVE_FLAIR_IDS,
    flair_to_cosia,
)


def predict_logits(
    model: torch.nn.Module,
    image: torch.Tensor,
) -> torch.Tensor:
    """Generate segmentation logits from a preprocessed image batch.

    The input must have shape (N, 3, 512, 512).
    The output has shape (N, 19, 512, 512).
    """

    # Validate input dimensions.
    expected_shape = (IN_CHANNELS, *IMAGE_SIZE)

    if image.ndim != 4 or tuple(image.shape[1:]) != expected_shape:
        raise ValueError(
            f"Expected input shape (N, {expected_shape}), "
            f"received {tuple(image.shape)}."
        )

    if image.shape[0] == 0:
        raise ValueError("Input batch must not be empty.")

    # Validate input data type.
    if image.dtype != torch.float32:
        raise TypeError("Input tensor must have dtype torch.float32.")

    # Reject invalid numerical values.
    if not torch.isfinite(image).all():
        raise ValueError("Input contains non-finite values.")

    # Use the device on which the model is already loaded.
    device = next(model.parameters()).device
    image = image.to(device)

    # Enable evaluation mode.
    model.eval()

    # Execute inference without gradient computation.
    with torch.inference_mode():
        logits = model(image)

    # Validate output dimensions.
    expected_output_shape = (
        image.shape[0],
        NUM_CLASSES,
        *IMAGE_SIZE,
    )

    if tuple(logits.shape) != expected_output_shape:
        raise RuntimeError(
            f"Expected output shape {expected_output_shape}, "
            f"received {tuple(logits.shape)}."
        )

    # Validate numerical stability.
    if not torch.isfinite(logits).all():
        raise RuntimeError("Model produced non-finite logits.")

    return logits


def suppress_inactive_classes(
    logits: torch.Tensor,
) -> torch.Tensor:
    """Suppress unsupported pretrained FLAIR classes.

    Returns a modified copy of the logits without
    changing the original tensor.
    """

    # Validate tensor dimensions and class count.
    if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Expected logits with shape "
            f"(N, {NUM_CLASSES}, H, W), "
            f"received {tuple(logits.shape)}."
        )

    # Ensure logits support negative infinity.
    if not torch.is_floating_point(logits):
        raise TypeError("Logits must be floating-point tensors.")

    # Reject invalid numerical values.
    if not torch.isfinite(logits).all():
        raise ValueError("Logits contain non-finite values.")

    # Preserve the original logits.
    restricted_logits = logits.clone()

    # Prevent inactive classes from winning argmax.
    restricted_logits[:, list(INACTIVE_FLAIR_IDS), :, :] = (
        float("-inf")
    )

    return restricted_logits


def logits_to_prediction(
    logits: torch.Tensor,
    suppress_inactive: bool = True,
) -> np.ndarray:
    """Convert FLAIR logits into CoSIA segmentation masks.

    Input shape: (N, 19, H, W).
    Output shape: (N, H, W).
    Output dtype: numpy.int64.
    """

    # Validate tensor dimensions and class count.
    if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
        raise ValueError(
            f"Expected logits with shape "
            f"(N, {NUM_CLASSES}, H, W), "
            f"received {tuple(logits.shape)}."
        )

    # Validate data type.
    if not torch.is_floating_point(logits):
        raise TypeError("Logits must be floating-point tensors.")

    # Reject invalid numerical values.
    if not torch.isfinite(logits).all():
        raise ValueError("Logits contain non-finite values.")

    # Optionally suppress unsupported pretrained classes.
    if suppress_inactive:
        logits = suppress_inactive_classes(logits)

    # Select the highest-scoring FLAIR class per pixel.
    flair_prediction = logits.argmax(dim=1)

    # Transfer predictions to CPU and convert to NumPy.
    flair_prediction = flair_prediction.detach().cpu().numpy()

    # Translate FLAIR class IDs into CoSIA class IDs.
    cosia_prediction = flair_to_cosia(flair_prediction)

    return cosia_prediction



def predict_image(
    model: torch.nn.Module,
    image_path: Path,
    suppress_inactive: bool = True,
) -> np.ndarray:
    """Generate a CoSIA terrain segmentation mask from an image.

    Returns a NumPy array with shape (512, 512)
    and dtype numpy.int64.
    """

    # Load and normalize the RGB image.
    image = preprocess_image(Path(image_path))

    # Convert the NumPy array into a PyTorch tensor
    # and add the batch dimension.
    image_tensor = torch.from_numpy(image).unsqueeze(0)

    # Generate model logits.
    logits = predict_logits(model, image_tensor)

    # Convert FLAIR logits into CoSIA predictions.
    prediction = logits_to_prediction(
        logits,
        suppress_inactive=suppress_inactive,
    )

    # Remove the batch dimension for a single image.
    prediction = prediction[0]

    # Validate the final segmentation mask.
    if prediction.shape != IMAGE_SIZE:
        raise RuntimeError(
            f"Expected prediction shape {IMAGE_SIZE}, "
            f"received {prediction.shape}."
        )

    return prediction

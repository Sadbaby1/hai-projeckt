"""CPU deployment of the exported terrain segmentation model."""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from hai_projeckt.ml.class_mapping import (
    ACTIVE_FLAIR_IDS, INACTIVE_FLAIR_IDS, FLAIR_TO_COSIA, flair_to_cosia,
)
from hai_projeckt.ml.model_config import (
    IN_CHANNELS, IMAGE_SIZE, NUM_CLASSES, RGB_BANDS, RGB_MEAN, RGB_STD,
    MODEL_ARCHITECTURE, ENCODER_NAME, IGNORE_INDEX,
)
from hai_projeckt.ml.preprocessing import preprocess_image

INPUT_SHAPE = (1, IN_CHANNELS, *IMAGE_SIZE)
OUTPUT_SHAPE = (1, NUM_CLASSES, *IMAGE_SIZE)


def validate_metadata(metadata: dict) -> None:
    """Reject exports incompatible with shared preprocessing and class IDs."""
    expected = {
        "in_channels": IN_CHANNELS,
        "num_classes": NUM_CLASSES,
        "architecture": MODEL_ARCHITECTURE,
        "encoder_name": ENCODER_NAME,
        "image_size": list(IMAGE_SIZE),
        "rgb_bands": list(RGB_BANDS),
        "rgb_mean": list(RGB_MEAN),
        "rgb_std": list(RGB_STD),
        "flair_to_cosia": {str(k): v for k, v in FLAIR_TO_COSIA.items()},
        "active_flair_ids": list(ACTIVE_FLAIR_IDS),
        "inactive_flair_ids": list(INACTIVE_FLAIR_IDS),
        "output_class_order": "FLAIR",
        "target_class_order": "CoSIA",
        "ignore_index": IGNORE_INDEX,
    }
    config = metadata.get("model_config", {})
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"Incompatible model metadata: {key}")
    for key, name, shape in (
        ("input", "image", INPUT_SHAPE), ("output", "logits", OUTPUT_SHAPE)
    ):
        spec = metadata.get(key, {})
        if (spec.get("name"), spec.get("shape"), spec.get("dtype")) != (
            name, list(shape), "float32"
        ):
            raise ValueError(f"Incompatible {key} metadata")
    if metadata["output"].get("order") != "FLAIR":
        raise ValueError("Expected FLAIR output order")
    if metadata.get("opset") != 17:
        raise ValueError("Expected export opset 17")


def _validate_array(array: np.ndarray, shape: tuple, name: str) -> None:
    """Check shape, dtype and numerical stability before using an array."""
    if not isinstance(array, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array")
    if array.shape != shape:
        raise ValueError(f"{name}: expected {shape}, got {array.shape}")
    if array.dtype != np.float32:
        raise TypeError(f"{name} must be float32")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")


def logits_to_prediction(logits: np.ndarray) -> np.ndarray:
    """Convert raw FLAIR logits to one (512, 512) int64 CoSIA mask."""
    _validate_array(logits, OUTPUT_SHAPE, "Logits")
    # Copy before suppression so callers can retain the original logits.
    restricted = logits.copy()
    restricted[:, list(INACTIVE_FLAIR_IDS), :, :] = -np.inf
    return flair_to_cosia(restricted.argmax(axis=1))[0]


class ONNXTerrainSegmenter:
    """Load once, then reuse a CPU inference session for multiple images."""

    def __init__(self, model_path: Path, metadata_path: Path | None = None):
        model_path = Path(model_path)
        metadata_path = (Path(metadata_path) if metadata_path is not None
                         else model_path.with_name("model_metadata.json"))
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        validate_metadata(metadata)

        # Verify the exported binary before opening the inference session.
        with model_path.open("rb") as stream:
            self.model_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
        if self.model_sha256 != metadata.get("onnx_sha256"):
            raise ValueError("ONNX model SHA-256 does not match metadata")

        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        if self.session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Expected CPU-only inference")
        # Verify the actual graph interface, not just the JSON description.
        for nodes, name, shape in (
            (self.session.get_inputs(), "image", INPUT_SHAPE),
            (self.session.get_outputs(), "logits", OUTPUT_SHAPE),
        ):
            if len(nodes) != 1:
                raise ValueError("Expected one input and one output")
            node = nodes[0]
            if (node.name, tuple(node.shape), node.type) != (
                name, shape, "tensor(float)"
            ):
                raise ValueError(f"Unexpected ONNX graph interface: {name}")

    def predict_logits(self, image: np.ndarray) -> np.ndarray:
        """Run inference on a normalized float32 NCHW image (batch size 1)."""
        _validate_array(image, INPUT_SHAPE, "Image")
        logits = self.session.run(
            ["logits"], {"image": np.ascontiguousarray(image)}
        )[0]
        _validate_array(logits, OUTPUT_SHAPE, "Logits")
        return logits

    def predict_image(self, image_path: Path) -> np.ndarray:
        """Read an RGB raster and return a CoSIA segmentation mask."""
        image = preprocess_image(Path(image_path))
        return logits_to_prediction(self.predict_logits(image[None, ...]))

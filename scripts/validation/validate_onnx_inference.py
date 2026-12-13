"""Validate deployment on the existing validation split, not the test split."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import rasterio

from hai_projeckt.ml.config import DATASET_ROOT, SPLITS_PATH, MODELS_DIR, RESULTS_DIR
from hai_projeckt.ml.class_mapping import ACTIVE_COSIA_IDS, FLAIR_TO_COSIA, INACTIVE_FLAIR_IDS
from hai_projeckt.ml.model_config import IMAGE_SIZE, NUM_CLASSES, IGNORE_INDEX
from hai_projeckt.ml.onnx_inference import (
    ONNXTerrainSegmenter, INPUT_SHAPE, OUTPUT_SHAPE, logits_to_prediction,
)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def validate_postprocessing():
    # Force every active channel to win in turn, even with larger inactive logits.
    logits = np.zeros(OUTPUT_SHAPE, dtype=np.float32)
    logits[:, list(INACTIVE_FLAIR_IDS)] = 100
    active = [i for i in range(NUM_CLASSES) if i not in INACTIVE_FLAIR_IDS]
    for column, flair_id in enumerate(active):
        logits[0, flair_id, :, column] = 10
    original = logits.copy()
    mask = logits_to_prediction(logits)
    for column, flair_id in enumerate(active):
        require(np.all(mask[:, column] == FLAIR_TO_COSIA[flair_id]), "Class mapping failed")
    require(np.array_equal(logits, original), "Raw logits were modified")
    require(np.isin(mask, ACTIVE_COSIA_IDS).all(), "Inactive class predicted")
    print("Suppression and class mapping: PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    run = args.run_name
    model = ONNXTerrainSegmenter(MODELS_DIR / "export" / run / "terrain_segmentation.onnx")
    validate_postprocessing()
    rng = np.random.default_rng(42)
    synthetic = rng.standard_normal(INPUT_SHAPE).astype(np.float32)
    model.predict_logits(synthetic)
    for bad in (synthetic[0], synthetic.astype(np.float64), np.full(INPUT_SHAPE, np.nan, np.float32)):
        try:
            model.predict_logits(bad)
        except (ValueError, TypeError):
            pass
        else:
            raise RuntimeError("Invalid input accepted")
    print("Synthetic inference and invalid input checks: PASSED")

    selection = json.loads((RESULTS_DIR / run / "model_selection.json").read_text(encoding="utf-8"))
    split_bytes = SPLITS_PATH.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(split_bytes).hexdigest() == selection["splits_sha256"], "Split fingerprint mismatch")
    metadata = json.loads((MODELS_DIR / "export" / run / "model_metadata.json").read_text(encoding="utf-8"))
    require(metadata["checkpoint_sha256"] == selection["checkpoint_sha256"], "Checkpoint fingerprint mismatch")
    samples = json.loads(split_bytes)["validation"]
    require(len(samples) == 32, "Expected the original 32 validation images")
    matrix = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    durations = []
    for index, sample in enumerate(samples):
        start = perf_counter()
        prediction = model.predict_image(DATASET_ROOT / sample["image"])
        durations.append(perf_counter() - start)
        require(prediction.shape == IMAGE_SIZE and prediction.dtype == np.int64, "Invalid mask")
        require(np.isin(prediction, ACTIVE_COSIA_IDS).all(), "Inactive class predicted")
        with rasterio.open(DATASET_ROOT / sample["mask"]) as src:
            require(src.count == 1, "Expected single-band reference mask")
            target = src.read(1)
        require(target.shape == IMAGE_SIZE and np.issubdtype(target.dtype, np.integer), "Invalid reference mask")
        require(np.all((target >= 0) & (target < NUM_CLASSES)), "Invalid reference IDs")
        valid = target != IGNORE_INDEX
        ids = target[valid].astype(np.int64) * NUM_CLASSES + prediction[valid]
        matrix += np.bincount(ids, minlength=NUM_CLASSES**2).reshape(matrix.shape)
        print(f"Validation image {index + 1}/{len(samples)}: PASSED")

    # Compare aggregate metrics against the selected checkpoint's validation record.
    diagonal = np.diag(matrix)
    union = matrix.sum(0) + matrix.sum(1) - diagonal
    accuracy = float(diagonal.sum() / matrix.sum())
    miou = float(np.mean(diagonal[union > 0] / union[union > 0]))
    history = json.loads((RESULTS_DIR / run / "training_history.json").read_text(encoding="utf-8"))
    reference = next(row["validation"] for row in history if row["epoch"] == selection["checkpoint_epoch"])
    require(int(matrix.sum()) == reference["valid_pixels"], "Valid pixel count mismatch")
    # Small CPU/GPU numerical differences are allowed; this is not pixelwise parity.
    tolerance = 0.0001
    for name, actual in (("pixel_accuracy", accuracy), ("mean_iou", miou)):
        expected = reference[name]
        print(f"{name}: ONNX={actual:.10f}, PyTorch={expected:.10f}, difference={abs(actual-expected):.10f}")
        require(abs(actual - expected) <= tolerance, f"{name} exceeds tolerance {tolerance}")
    print("Valid pixels:", int(matrix.sum()))
    print("Pixel accuracy:", accuracy)
    print("Mean IoU:", miou)
    print("Mean image inference pipeline time:", float(np.mean(durations)), "seconds")
    require("torch" not in sys.modules and "torchvision" not in sys.modules, "Training dependency imported")
    print("ONNX Runtime:", ort.__version__)
    print("Model SHA-256:", model.model_sha256)
    print("Local validation pipeline: PASSED")


if __name__ == "__main__":
    main()

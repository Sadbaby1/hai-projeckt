import argparse
import json
import math
import time

import torch

from hai_projeckt.ml.config import CHECKPOINTS_DIR, RESULTS_DIR
from training.model_config import BATCH_SIZE, NUM_WORKERS
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES
from training.dataloaders import create_dataloaders
from scripts.validation.validate_checkpoints import restore_model, verify_run, sha256, require
from training.losses import create_loss_function
from training.checkpoints import load_checkpoint
from training.evaluate import validate_one_epoch
from training.trainer import select_device


def evaluate_test_set(run_name, requested_device="auto"):
    """Evaluate the best trained checkpoint on the held-out test set."""

    manifest = verify_run(run_name)
    output_path = RESULTS_DIR / run_name / "test_evaluation.json"
    if output_path.exists():
        raise FileExistsError(f"Test results already exist: {output_path}")
    checkpoint_path = CHECKPOINTS_DIR / run_name / "best_model.pt"
    report = json.loads((RESULTS_DIR / run_name / "checkpoint_validation.json").read_text(encoding="utf-8"))
    require(report["run_name"] == run_name, "Validation report run mismatch")
    require(report["best_sha256"] == sha256(checkpoint_path), "Checkpoint changed after validation")
    device = select_device(requested_device)
    checkpoint = load_checkpoint(checkpoint_path, device="cpu")
    require(checkpoint["epoch"] == manifest["summary"]["best_epoch"], "Best epoch mismatch")
    model = restore_model(checkpoint, device)

    # Load the reserved test dataset.
    _, _, test_loader = create_dataloaders(
        batch_size=BATCH_SIZE,
        num_workers=NUM_WORKERS,
    )

    criterion = create_loss_function()

    print("\n--- Test Evaluation Configuration ---")
    print(f"Experiment: {run_name}")
    print(f"Device: {device}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Test images: {len(test_loader.dataset)}")
    print(f"Test batches: {len(test_loader)}")
    print(
        f"Best validation mIoU: "
        f"{checkpoint['best_mean_iou']:.4%}"
    )

    # Synchronize GPU operations before measuring duration.
    if device.type == "cuda":
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    # Reuse the existing evaluation loop.
    # No training or optimizer is involved.
    results = validate_one_epoch(
        model,
        test_loader,
        criterion,
        device,
        return_confusion_matrix=True,
    )

    if device.type == "cuda":
        torch.cuda.synchronize()

    duration = time.perf_counter() - start_time

    # Convert undefined IoU values to JSON-compatible null.
    results["per_class_iou"] = [
        None if math.isnan(value) else value
        for value in results["per_class_iou"]
    ]

    # Display aggregate test metrics.
    print("\n--- Test Evaluation Results ---")
    print(f"Loss: {results['loss']:.6f}")
    print(f"Pixel accuracy: {results['pixel_accuracy']:.4%}")
    print(f"Mean IoU: {results['mean_iou']:.4%}")
    print(f"Valid pixels: {results['valid_pixels']:,}")
    print(f"Processed batches: {results['processed_batches']}")
    print(f"Skipped batches: {results['skipped_batches']}")
    print(f"Evaluation duration: {duration:.2f}s")

    # Display individual terrain class performance.
    print("\n--- Per-Class IoU ---")

    for class_id, (class_name, _) in TERRAIN_CLASSES.items():

        iou = results["per_class_iou"][class_id]

        iou_text = "N/A" if iou is None else f"{iou:.4%}"

        print(f"{class_id:2d} | {class_name:<25} | {iou_text}")

    # Combine experiment metadata and evaluation results.
    evaluation = {
        "run_name": run_name,
        "checkpoint_sha256": report["best_sha256"],
        "splits_sha256": manifest["splits_sha256"],
        "training_commit": manifest["commit"],
        "model_config": checkpoint["model_config"],
        "confusion_matrix_order": "CoSIA; rows reference, columns prediction",
        "checkpoint_epoch": checkpoint["epoch"],
        "best_validation_miou": checkpoint["best_mean_iou"],
        "device": str(device),
        "test_images": len(test_loader.dataset),
        "duration_seconds": duration,
        "test_metrics": results,
        "terrain_classes": {
            class_id: class_name
            for class_id, (class_name, _) in TERRAIN_CLASSES.items()
        },
    }

    # Save the evaluation results for future comparisons.
    output_path = (
        RESULTS_DIR / run_name / "test_evaluation.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open("x", encoding="utf-8") as file:
        json.dump(
            evaluation,
            file,
            indent=4,
            allow_nan=False,
        )

    print(f"\nEvaluation saved to: {output_path}")

    return evaluation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate a trained model on the test dataset."
    )

    parser.add_argument(
        "--run-name",
        required=True,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    evaluate_test_set(
        run_name=args.run_name,
        requested_device=args.device,
    )

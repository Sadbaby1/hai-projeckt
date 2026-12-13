import argparse

import matplotlib.pyplot as plt
import torch
import numpy as np

from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from hai_projeckt.ml.config import CHECKPOINTS_DIR, RESULTS_DIR
from hai_projeckt.ml.terrain_classes import TERRAIN_CLASSES
from training.terrain_dataset import TerrainDataset
from scripts.validation.validate_checkpoints import restore_model, verify_run
from hai_projeckt.ml.inference import predict_logits, logits_to_prediction
from hai_projeckt.ml.model_config import RGB_MEAN, RGB_STD
from training.checkpoints import load_checkpoint
from training.trainer import select_device


def visualize_predictions(
    run_name,
    split="validation",
    num_samples=5,
    requested_device="auto",
):
    """Visualize trained terrain segmentation predictions."""

    verify_run(run_name)
    if split == "test" and not (RESULTS_DIR / run_name / "test_evaluation.json").is_file():
        raise RuntimeError("Complete the final test evaluation before visualizing test samples.")

    # Select the execution device.
    device = select_device(requested_device)

    # Load the best trained checkpoint.
    checkpoint_path = (
        CHECKPOINTS_DIR / run_name / "best_model.pt"
    )

    checkpoint = load_checkpoint(
        checkpoint_path,
        device="cpu",
    )

    config = checkpoint["model_config"]
    model = restore_model(checkpoint, device)

    # Load the selected dataset split.
    dataset = TerrainDataset(split=split)

    if not 1 <= num_samples <= len(dataset):
        raise ValueError("Invalid number of samples.")

    # Create the shared terrain color palette.
    colors = [
        TERRAIN_CLASSES[class_id][1]
        for class_id in range(len(TERRAIN_CLASSES))
    ]

    cmap = ListedColormap(colors)

    norm = BoundaryNorm(
        np.arange(len(colors) + 1) - 0.5,
        cmap.N,
    )

    # Create the output directory.
    output_dir = (
        RESULTS_DIR / run_name / "predictions" / split
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n--- Prediction Visualization ---")
    print(f"Experiment: {run_name}")
    print(f"Checkpoint epoch: {checkpoint['epoch']}")
    print(f"Device: {device}")
    print(f"Dataset split: {split}")
    print(f"Selected images: {num_samples}")

    # Select evenly spaced samples reproducibly.
    indices = torch.linspace(
        0,
        len(dataset) - 1,
        steps=num_samples,
    ).long().tolist()

    # Disable gradient computation during inference.
    with torch.inference_mode():

        for index in indices:

            image, mask = dataset[index]

            # Add the batch dimension and transfer to device.
            model_input = image.unsqueeze(0).to(device)

            # Generate raw segmentation logits.
            logits = predict_logits(model, model_input)

            # Convert logits into predicted class IDs.
            prediction = torch.from_numpy(logits_to_prediction(logits)[0])

            # Verify spatial alignment.
            assert prediction.shape == mask.shape

            # Use only RGB channels for visualization.
            rgb_image = image.permute(1, 2, 0).numpy()
            rgb_image = np.clip(np.rint(rgb_image * np.array(RGB_STD) + np.array(RGB_MEAN)), 0, 255).astype(np.uint8)

            ground_truth = mask.numpy()
            predicted_mask = prediction.numpy()

            # Calculate sample-level pixel accuracy.
            valid = mask != config["ignore_index"]

            if valid.any():
                accuracy = (
                    (prediction[valid] == mask[valid])
                    .float()
                    .mean()
                    .item()
                )
            else:
                accuracy = float("nan")

            # Create the comparison figure.
            fig, axes = plt.subplots(
                1, 3, figsize=(16, 7)
            )

            axes[0].imshow(rgb_image)
            axes[0].set_title("Original aerial image")

            axes[1].imshow(
                ground_truth,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
            axes[1].set_title("Ground truth")

            axes[2].imshow(
                predicted_mask,
                cmap=cmap,
                norm=norm,
                interpolation="nearest",
            )
            axes[2].set_title(
                f"Prediction — Accuracy: {accuracy:.2%}"
            )

            for ax in axes:
                ax.axis("off")

            # Identify classes present in either mask.
            present_classes = sorted(
                set(mask.unique().tolist())
                | set(prediction.unique().tolist())
            )

            # Generate a legend for the displayed classes.
            legend_handles = [
                Patch(
                    facecolor=TERRAIN_CLASSES[class_id][1],
                    label=TERRAIN_CLASSES[class_id][0],
                )
                for class_id in present_classes
            ]

            fig.legend(
                handles=legend_handles,
                loc="lower center",
                ncol=4,
                fontsize=9,
            )

            fig.suptitle(
                f"{run_name} | {split} | Sample {index}",
                fontsize=15,
            )

            fig.tight_layout(
                rect=[0, 0.18, 1, 0.94]
            )

            # Save the comparison figure.
            output_path = (
                output_dir / f"sample_{index:03d}.png"
            )

            fig.savefig(output_path, dpi=300)
            plt.close(fig)

            print(
                f"Sample {index:03d} | "
                f"Accuracy: {accuracy:.2%} | "
                f"Saved: {output_path.name}"
            )

    print(f"\nPredictions saved to: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize terrain segmentation predictions."
    )

    parser.add_argument(
        "--run-name",
        required=True,
    )

    parser.add_argument(
        "--split",
        choices=["train", "validation", "test"],
        default="validation",
    )

    parser.add_argument(
        "--num-samples",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda"],
        default="auto",
    )

    args = parser.parse_args()

    visualize_predictions(
        run_name=args.run_name,
        split=args.split,
        num_samples=args.num_samples,
        requested_device=args.device,
    )

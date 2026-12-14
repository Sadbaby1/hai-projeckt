import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

from hai_projeckt.ml.config import RESULTS_DIR


def plot_training_history(run_name, output_dir=None):
    """Generate learning curves for a completed training experiment."""

    # Locate the experiment directory and training history.
    run_dir = RESULTS_DIR / run_name
    history_path = run_dir / "training_history.json"

    if not history_path.is_file():
        raise FileNotFoundError(
            f"Training history not found: {history_path}"
        )

    # Load the recorded training and validation metrics.
    with history_path.open("r", encoding="utf-8") as file:
        history = json.load(file)

    if not history:
        raise ValueError("Training history is empty.")

    epochs = [record["epoch"] for record in history]

    # Identify the best epoch using validation mIoU.
    best_record = max(
        history,
        key=lambda record: record["validation"]["mean_iou"],
    )

    best_epoch = best_record["epoch"]
    best_miou = best_record["validation"]["mean_iou"]

    # Define the metrics, axis labels, and conversion factors.
    metrics = [
        ("loss", "Loss", 1),
        ("pixel_accuracy", "Pixel Accuracy (%)", 100),
        ("mean_iou", "Mean IoU (%)", 100),
    ]

    # Keep existing experiment figures intact by default.
    output_dir = Path(output_dir) if output_dir else run_dir / "regenerated_curves"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create a separate figure for each metric.
    for metric, label, scale in metrics:

        train_values = [
            record["train"][metric] * scale
            if record["train"] is not None else float("nan")
            for record in history
        ]

        val_values = [
            record["validation"][metric] * scale
            for record in history
        ]

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.plot(
            epochs,
            train_values,
            label="Training",
            marker="o",
            markersize=3,
        )

        ax.plot(
            epochs,
            val_values,
            label="Validation",
            marker="o",
            markersize=3,
        )

        # Highlight the epoch selected for the best checkpoint.
        ax.axvline(
            x=best_epoch,
            color="gray",
            linestyle="--",
            label=f"Best checkpoint (epoch {best_epoch})",
        )

        ax.set_title(f"{run_name} — {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()

        # Save the figure inside the experiment directory.
        output_path = output_dir / f"{metric}_curve.png"

        fig.savefig(output_path, dpi=300)
        plt.close(fig)

        print(f"Saved: {output_path}")

    # Display an experiment summary.
    print("\n--- Learning Curve Summary ---")
    print(f"Experiment: {run_name}")
    print(f"Completed training epochs: {sum(row['train'] is not None for row in history)}")
    print(f"Best checkpoint epoch: {best_epoch}")
    print(f"Best validation mIoU: {best_miou:.4%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visualize model training history."
    )

    parser.add_argument(
        "--run-name",
        required=True,
        help="Name of the training experiment.",
    )

    args = parser.parse_args()

    plot_training_history(args.run_name)
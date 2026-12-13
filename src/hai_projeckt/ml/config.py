from pathlib import Path
import os

# Locate the HAI project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]

# Default dataset location in the original thesis repository.
DEFAULT_DATASET_ROOT = (
    PROJECT_ROOT.parent
    / "ai-terrain-segmentation"
    / "FLAIR-HUB_TOY"
)

# Allow a custom dataset location for other team members.
DATASET_ROOT = Path(
    os.environ.get(
        "FLAIR_DATASET_ROOT",
        DEFAULT_DATASET_ROOT
    )
).expanduser().resolve()

# Project directories.
TRAINING_DIR = PROJECT_ROOT / "training"
MODELS_DIR = PROJECT_ROOT / "models"
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
EXAMPLES_DIR = PROJECT_ROOT / "examples"
DOCS_DIR = PROJECT_ROOT / "docs"

# Location of the geographical dataset splits.
SPLITS_PATH = TRAINING_DIR / "splits.json"

# Validate configuration paths.
if __name__ == "__main__":
    print("Project root:", PROJECT_ROOT)
    print("Dataset root:", DATASET_ROOT)
    print("Dataset exists:", DATASET_ROOT.is_dir())
    print("Splits path:", SPLITS_PATH)
    print("Splits file exists:", SPLITS_PATH.is_file())
    print("Models directory:", MODELS_DIR)
    print("Checkpoints directory:", CHECKPOINTS_DIR)
    print("Results directory:", RESULTS_DIR)
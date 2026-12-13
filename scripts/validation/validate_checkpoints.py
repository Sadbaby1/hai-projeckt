"""Validate saved pretrained model checkpoints without reading test data."""

import argparse
import hashlib
import json
import math
import re

import torch

from hai_projeckt.ml.config import CHECKPOINTS_DIR, RESULTS_DIR, SPLITS_PATH
from hai_projeckt.ml import model_config as cfg
from hai_projeckt.ml.class_mapping import FLAIR_TO_COSIA, ACTIVE_FLAIR_IDS, INACTIVE_FLAIR_IDS
from hai_projeckt.ml.model import (
    create_model, download_pretrained_checkpoint, extract_pretrained_state_dict,
)
from training.checkpoints import load_checkpoint
from training.optimizers import create_optimizer


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify_run(run_name):
    # Verify the original split, allowing Windows CRLF line endings.
    require(re.fullmatch(r"[A-Za-z0-9_-]+", run_name), "Invalid run name")
    manifest = json.loads((RESULTS_DIR / run_name / "run_manifest.json").read_text(encoding="utf-8"))
    require(manifest["selected_run"] == run_name, "Manifest run mismatch")
    split_hash = hashlib.sha256(SPLITS_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    require(split_hash == manifest["splits_sha256"], "Dataset split mismatch")
    return manifest


def restore_model(checkpoint, device="cpu"):
    # Check every saved model configuration field before strict loading.
    expected = {
        "architecture": cfg.MODEL_ARCHITECTURE, "encoder_name": cfg.ENCODER_NAME,
        "in_channels": cfg.IN_CHANNELS, "num_classes": cfg.NUM_CLASSES,
        "image_size": cfg.IMAGE_SIZE, "ignore_index": cfg.IGNORE_INDEX,
        "output_class_order": "FLAIR", "target_class_order": "CoSIA",
        "flair_to_cosia": dict(FLAIR_TO_COSIA),
        "active_flair_ids": list(ACTIVE_FLAIR_IDS),
        "inactive_flair_ids": list(INACTIVE_FLAIR_IDS),
        "rgb_mean": cfg.RGB_MEAN, "rgb_std": cfg.RGB_STD, "rgb_bands": cfg.RGB_BANDS,
        "pretrained_repository": cfg.MODEL_REPO_ID, "pretrained_revision": cfg.MODEL_REVISION,
        "pretrained_filename": cfg.MODEL_FILENAME, "pretrained_sha256": cfg.MODEL_SHA256,
    }
    for key, value in expected.items():
        require(checkpoint["model_config"].get(key) == value, f"Metadata mismatch: {key}")
    model = create_model()
    state = checkpoint["model_state_dict"]
    for key, tensor in model.state_dict().items():
        require(key in state and state[key].dtype == tensor.dtype, f"Missing key or dtype mismatch: {key}")
        require(torch.isfinite(state[key]).all().item(), f"Non-finite tensor: {key}")
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def validate_checkpoints(run_name):
    manifest = verify_run(run_name)
    history = json.loads((RESULTS_DIR / run_name / "training_history.json").read_text(encoding="utf-8"))
    require(bool(history), "Empty training history")
    require([r["epoch"] for r in history] == list(range(len(history))), "Invalid epoch sequence")
    require(all(math.isfinite(r["validation"]["mean_iou"]) for r in history), "Invalid validation score")
    best = max(history, key=lambda r: r["validation"]["mean_iou"])
    score = best["validation"]["mean_iou"]
    require(manifest["summary"]["best_epoch"] == best["epoch"], "Manifest best epoch mismatch")
    require(math.isclose(manifest["summary"]["best_validation_miou"], score), "Manifest score mismatch")
    report = {"run_name": run_name, "best_epoch": best["epoch"], "last_epoch": history[-1]["epoch"], "best_validation_miou": score}
    for name, record in (("best", best), ("last", history[-1])):
        path = CHECKPOINTS_DIR / run_name / f"{name}_model.pt"
        checkpoint = load_checkpoint(path, device="cpu")
        require(checkpoint["epoch"] == record["epoch"], f"{name}: epoch mismatch")
        require(math.isclose(checkpoint["best_mean_iou"], score), f"{name}: score mismatch")
        require(checkpoint["validation_metrics"] == record["validation"], f"{name}: metrics mismatch")
        require(checkpoint["train_metrics"] == record["train"], f"{name}: train metrics mismatch")
        model = restore_model(checkpoint)
        optimizer = create_optimizer(model)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        require(bool(optimizer.state) == (record["epoch"] > 0), f"{name}: optimizer state mismatch")
        with torch.inference_mode():
            logits = model(torch.zeros(1, cfg.IN_CHANNELS, *cfg.IMAGE_SIZE))
        require(tuple(logits.shape) == (1, cfg.NUM_CLASSES, *cfg.IMAGE_SIZE), "Invalid output shape")
        require(torch.isfinite(logits).all().item(), "Non-finite logits")
        if record["epoch"] == 0:
            # Compare all parameters AND buffers with the pinned original weights.
            original = extract_pretrained_state_dict(download_pretrained_checkpoint())
            state = checkpoint["model_state_dict"]
            require(state.keys() == original.keys(), "Original keys mismatch")
            require(all(state[k].dtype == original[k].dtype and torch.equal(state[k], original[k]) for k in state), "Epoch-zero weights differ from original")
            report["epoch_zero_matches_pretrained"] = True
            del original, state
        report[f"{name}_sha256"] = sha256(path)
        print(f"{name}: epoch {record['epoch']}, restoration and forward pass passed")
        del checkpoint, model, optimizer, logits
    path = RESULTS_DIR / run_name / "checkpoint_validation.json"
    path.write_text(json.dumps(report, indent=4, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=4))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", required=True)
    validate_checkpoints(parser.parse_args().run_name)

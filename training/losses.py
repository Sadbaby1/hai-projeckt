"""Active-class supervision with original FLAIR output order."""
import torch
from torch import nn
from hai_projeckt.ml.class_mapping import FLAIR_TO_COSIA, ACTIVE_FLAIR_IDS
from training.model_config import NUM_CLASSES, IGNORE_INDEX


class ActiveClassLoss(nn.Module):
    """Use only active logits; keep original CoSIA masks unchanged."""

    def __init__(self):
        super().__init__()
        # Sorted FLAIR order also preserves inference argmax tie behavior.
        active = sorted(ACTIVE_FLAIR_IDS)
        cosia = [FLAIR_TO_COSIA[i] for i in active]
        lookup = torch.full((NUM_CLASSES,), IGNORE_INDEX, dtype=torch.long)
        for compact_id, cosia_id in enumerate(cosia):
            lookup[cosia_id] = compact_id
        self.register_buffer("active_flair", torch.tensor(active, dtype=torch.long))
        self.register_buffer("active_cosia", torch.tensor(cosia, dtype=torch.long))
        self.register_buffer("target_lookup", lookup)
        self.cross_entropy = nn.CrossEntropyLoss(ignore_index=IGNORE_INDEX)

    def prepare_targets(self, masks):
        if masks.dtype != torch.long or masks.ndim != 3:
            raise ValueError("Expected int64 masks of shape (N,H,W).")
        if ((masks < 0) | (masks >= NUM_CLASSES)).any():
            raise ValueError("Invalid CoSIA class ID.")
        return self.target_lookup[masks]

    def active_logits(self, logits):
        if logits.ndim != 4 or logits.shape[1] != NUM_CLASSES:
            raise ValueError("Invalid model output shape.")
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite model logits.")
        return logits.index_select(1, self.active_flair)

    def forward(self, logits, masks):
        targets = self.prepare_targets(masks)
        active = self.active_logits(logits)
        if not (targets != IGNORE_INDEX).any():
            # Differentiable zero for an entirely unsupervised batch.
            return active.sum() * 0.0
        return self.cross_entropy(active, targets)

    def predict_cosia(self, logits):
        return self.active_cosia[self.active_logits(logits).argmax(dim=1)]


def create_loss_function():
    return ActiveClassLoss()

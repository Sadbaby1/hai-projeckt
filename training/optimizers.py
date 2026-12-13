import torch

from training.model_config import LEARNING_RATE


def create_optimizer(model):
    """Create the Adam optimizer for model training."""

    # Optimize only parameters that require gradients.
    trainable_parameters = filter(
        lambda parameter: parameter.requires_grad,
        model.parameters(),
    )

    # Initialize Adam using the centralized learning rate.
    optimizer = torch.optim.Adam(
        trainable_parameters,
        lr=LEARNING_RATE,
    )

    return optimizer
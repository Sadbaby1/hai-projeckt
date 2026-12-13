
import math


class EarlyStopping:
    """Stop training when validation mIoU stops improving."""

    def __init__(self, patience=10, min_delta=0.0001):

        if patience < 1:
            raise ValueError("Patience must be positive.")

        if not math.isfinite(min_delta) or min_delta < 0:
            raise ValueError("Invalid minimum improvement.")

        self.patience = patience
        self.min_delta = min_delta

        # Track the best meaningful improvement.
        self.best_score = float("-inf")

        # Count consecutive epochs without improvement.
        self.counter = 0

        self.should_stop = False

    def step(self, score):
        """Update early stopping using the current score."""

        if not math.isfinite(score):
            raise ValueError("Validation score must be finite.")

        # Check for meaningful improvement.
        if score > self.best_score + self.min_delta:

            self.best_score = score

            # Reset patience after improvement.
            self.counter = 0

        else:

            # No meaningful improvement.
            self.counter += 1

            if self.counter >= self.patience:
                self.should_stop = True

        return self.should_stop

"""Training module for chess vision neural network."""

from .trainer import ChessTrainer
from .scheduler import WarmupCosineScheduler

__all__ = ["ChessTrainer", "WarmupCosineScheduler"]

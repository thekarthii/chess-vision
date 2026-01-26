"""Multi-head evaluation system for chess position analysis."""

from .heads import TacticalHead, PositionalHead, EndgameHead
from .evaluator import MultiHeadEvaluator

__all__ = [
    "TacticalHead",
    "PositionalHead", 
    "EndgameHead",
    "MultiHeadEvaluator",
]

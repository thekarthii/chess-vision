"""Chess Vision: Neural network chess engine with interpretable visualizations."""

from chess_vision.engine import ChessVisionEngine
from chess_vision.model import ChessNet, MultiHeadEvaluator
from chess_vision.visualization import HeatmapGenerator, AttentionVisualizer

__version__ = "0.1.0"
__all__ = [
    "ChessVisionEngine",
    "ChessNet",
    "MultiHeadEvaluator",
    "HeatmapGenerator",
    "AttentionVisualizer",
]

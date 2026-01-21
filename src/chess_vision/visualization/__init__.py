"""Visualization module for chess-vision.

Provides heatmap generation, attention visualization,
and neural network activation exploration tools.
"""

from .heatmap import HeatmapGenerator
from .attention import AttentionVisualizer

__all__ = ["HeatmapGenerator", "AttentionVisualizer"]

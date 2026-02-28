"""Visualization tools for chess model interpretability.

This package provides modules for generating visual representations
of neural network predictions and internal states, including heatmaps
and attention pattern visualizations.

Modules:
    heatmap: Generate influence and positional heatmaps.
    attention: Visualize transformer attention patterns.
"""

from chess_vision.visualization.heatmap import (
    HeatmapGenerator,
    create_positional_heatmap,
)
from chess_vision.visualization.attention import (
    AttentionVisualizer,
    AttentionWeights,
    extract_attention_patterns,
)

__all__ = [
    "HeatmapGenerator",
    "create_positional_heatmap",
    "AttentionVisualizer",
    "AttentionWeights",
    "extract_attention_patterns",
]

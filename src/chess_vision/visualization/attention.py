"""Attention visualization for chess model interpretability.

This module provides tools for visualizing attention patterns in the
chess neural network, revealing which squares and pieces the model
focuses on during move prediction and position evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn


@dataclass
class AttentionWeights:
    """Container for attention weight data.
    
    Attributes:
        weights: Raw attention weight tensor.
        head_index: Index of the attention head.
        layer_index: Index of the layer in the network.
        source_squares: List of source square indices.
        target_squares: List of target square indices.
    """
    weights: torch.Tensor
    head_index: int
    layer_index: int
    source_squares: Optional[List[int]] = None
    target_squares: Optional[List[int]] = None


class AttentionVisualizer:
    """Visualizes attention patterns from transformer-based chess models.
    
    Extracts and renders attention weights to show how the model attends
    to different squares when making predictions. Supports multi-head
    attention visualization and layer-by-layer exploration.
    
    Attributes:
        num_heads: Number of attention heads to visualize.
        head_dim: Dimension of each attention head.
        square_size: Size of each square in the output visualization.
    """
    
    def __init__(
        self,
        num_heads: int = 8,
        head_dim: int = 64,
        square_size: int = 64
    ) -> None:
        """Initialize the attention visualizer.
        
        Args:
            num_heads: Number of attention heads in the model.
            head_dim: Dimension of each attention head.
            square_size: Pixel size per square in output images.
        """
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.square_size = square_size
        self._attention_hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._captured_attention: Dict[str, torch.Tensor] = {}
    
    def register_hooks(self, model: nn.Module) -> None:
        """Register forward hooks to capture attention weights.
        
        Attaches hooks to attention layers in the model to capture
        attention weights during forward passes.
        
        Args:
            model: The neural network model to attach hooks to.
        """
        self.remove_hooks()
        
        for name, module in model.named_modules():
            if self._is_attention_layer(module):
                hook = module.register_forward_hook(
                    self._create_attention_hook(name)
                )
                self._attention_hooks.append(hook)
    
    def remove_hooks(self) -> None:
        """Remove all registered attention hooks."""
        for hook in self._attention_hooks:
            hook.remove()
        self._attention_hooks.clear()
        self._captured_attention.clear()
    
    def get_attention_map(
        self,
        layer_name: str,
        head_index: Optional[int] = None
    ) -> Optional[AttentionWeights]:
        """Retrieve captured attention weights for a layer.
        
        Args:
            layer_name: Name of the attention layer.
            head_index: Specific head index, or None for all heads.
            
        Returns:
            AttentionWeights object if available, None otherwise.
        """
        if layer_name not in self._captured_attention:
            return None
        
        weights = self._captured_attention[layer_name]
        
        if head_index is not None:
            weights = weights[:, head_index:head_index+1, :, :]
        
        return AttentionWeights(
            weights=weights,
            head_index=head_index or 0,
            layer_index=self._get_layer_index(layer_name)
        )
    
    def visualize_attention(
        self,
        attention: AttentionWeights,
        source_square: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Generate attention visualization image.
        
        Creates a visual representation of attention weights, optionally
        focused on attention from a specific source square.
        
        Args:
            attention: AttentionWeights object to visualize.
            source_square: Optional (row, col) to show attention from.
            
        Returns:
            RGB image array of shape (H, W, 3).
        """
        weights = attention.weights.squeeze(0).cpu().detach().numpy()
        
        # Handle multi-head by averaging
        if weights.ndim == 3:
            weights = weights.mean(axis=0)
        
        # Reshape to 8x8 if needed
        if weights.shape[0] == 64:
            weights = weights.reshape(8, 8, 8, 8)
            
            if source_square is not None:
                row, col = source_square
                weights = weights[row, col]
            else:
                weights = weights.mean(axis=(0, 1))
        
        # Normalize
        weights = self._normalize_weights(weights)
        
        # Create visualization
        return self._render_board_heatmap(weights)
    
    def visualize_all_heads(
        self,
        attention: AttentionWeights,
        grid_cols: int = 4
    ) -> np.ndarray:
        """Visualize all attention heads in a grid.
        
        Args:
            attention: AttentionWeights with multi-head data.
            grid_cols: Number of columns in the output grid.
            
        Returns:
            Grid image showing all attention heads.
        """
        weights = attention.weights.squeeze(0)
        num_heads = weights.shape[0]
        grid_rows = (num_heads + grid_cols - 1) // grid_cols
        
        cell_size = 8 * self.square_size
        grid = np.zeros(
            (grid_rows * cell_size, grid_cols * cell_size, 3),
            dtype=np.uint8
        )
        
        for i in range(num_heads):
            row = i // grid_cols
            col = i % grid_cols
            
            head_weights = weights[i].cpu().detach().numpy()
            if head_weights.shape[0] == 64:
                head_weights = head_weights.reshape(8, 8, 8, 8).mean(axis=(0, 1))
            
            head_weights = self._normalize_weights(head_weights)
            head_img = self._render_board_heatmap(head_weights)
            
            y_start = row * cell_size
            x_start = col * cell_size
            grid[y_start:y_start+cell_size, x_start:x_start+cell_size] = head_img
        
        return grid
    
    def _is_attention_layer(self, module: nn.Module) -> bool:
        """Check if module is an attention layer."""
        return (
            hasattr(module, "attention_weights") or
            isinstance(module, nn.MultiheadAttention) or
            "attention" in module.__class__.__name__.lower()
        )
    
    def _create_attention_hook(self, name: str):
        """Create a forward hook for capturing attention."""
        def hook(module, input, output):
            if isinstance(output, tuple) and len(output) > 1:
                self._captured_attention[name] = output[1]
            elif hasattr(module, "attention_weights"):
                self._captured_attention[name] = module.attention_weights
        return hook
    
    def _get_layer_index(self, layer_name: str) -> int:
        """Extract layer index from layer name."""
        import re
        match = re.search(r"(\d+)", layer_name)
        return int(match.group(1)) if match else 0
    
    def _normalize_weights(self, weights: np.ndarray) -> np.ndarray:
        """Normalize weights to [0, 1] range."""
        min_val = weights.min()
        max_val = weights.max()
        
        if max_val - min_val < 1e-8:
            return np.zeros_like(weights)
        
        return (weights - min_val) / (max_val - min_val)
    
    def _render_board_heatmap(self, weights: np.ndarray) -> np.ndarray:
        """Render 8x8 weights as a board heatmap image."""
        import matplotlib.pyplot as plt
        
        cmap = plt.get_cmap("plasma")
        
        # Ensure 8x8 shape
        if weights.shape != (8, 8):
            weights = weights.reshape(8, 8) if weights.size == 64 else np.zeros((8, 8))
        
        # Apply colormap
        colored = cmap(weights)
        
        # Scale up to target size
        output_size = 8 * self.square_size
        img = np.zeros((output_size, output_size, 3), dtype=np.uint8)
        
        for row in range(8):
            for col in range(8):
                color = (colored[row, col, :3] * 255).astype(np.uint8)
                y_start = row * self.square_size
                x_start = col * self.square_size
                img[
                    y_start:y_start + self.square_size,
                    x_start:x_start + self.square_size
                ] = color
        
        return img


def extract_attention_patterns(
    model: nn.Module,
    board_tensor: torch.Tensor
) -> Dict[str, AttentionWeights]:
    """Extract all attention patterns from a forward pass.
    
    Convenience function to capture attention from all layers
    in a single forward pass.
    
    Args:
        model: The chess model to analyze.
        board_tensor: Input board tensor.
        
    Returns:
        Dictionary mapping layer names to AttentionWeights.
    """
    visualizer = AttentionVisualizer()
    visualizer.register_hooks(model)
    
    with torch.no_grad():
        model(board_tensor)
    
    results = {}
    for name in visualizer._captured_attention:
        results[name] = visualizer.get_attention_map(name)
    
    visualizer.remove_hooks()
    return results

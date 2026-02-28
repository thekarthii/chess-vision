"""Heatmap generation for chess board visualization.

This module provides functionality for generating real-time heatmaps
showing piece influence zones, attack vectors, and positional strength
across the chess board.
"""

from __future__ import annotations

from typing import Optional, Tuple, Union, List

import numpy as np
import torch
import torch.nn.functional as F


class HeatmapGenerator:
    """Generates visual heatmaps from neural network outputs.
    
    This class transforms model predictions and intermediate activations
    into interpretable heatmaps that visualize piece influence, attack
    patterns, and positional evaluations.
    
    Attributes:
        resolution: Output resolution for generated heatmaps.
        colormap: Name of the colormap to use for visualization.
        normalize: Whether to normalize output values to [0, 1].
        smoothing: Gaussian smoothing sigma for heatmap interpolation.
    """
    
    def __init__(
        self,
        resolution: Tuple[int, int] = (512, 512),
        colormap: str = "viridis",
        normalize: bool = True,
        smoothing: float = 1.0
    ) -> None:
        """Initialize the heatmap generator.
        
        Args:
            resolution: Output image resolution as (height, width).
            colormap: Matplotlib colormap name for color mapping.
            normalize: If True, normalize values to [0, 1] range.
            smoothing: Gaussian blur sigma for smooth transitions.
        """
        self.resolution = resolution
        self.colormap = colormap
        self.normalize = normalize
        self.smoothing = smoothing
        self._cache: dict = {}
    
    def generate(
        self,
        activations: torch.Tensor,
        layer_name: Optional[str] = None
    ) -> np.ndarray:
        """Generate a heatmap from neural network activations.
        
        Transforms activation tensor into a visual heatmap by aggregating
        channel information and applying spatial interpolation.
        
        Args:
            activations: Activation tensor of shape (B, C, H, W) or (C, H, W).
            layer_name: Optional layer identifier for caching.
            
        Returns:
            Heatmap array of shape (resolution[0], resolution[1], 3) with
            RGB values in range [0, 255].
            
        Raises:
            ValueError: If activations tensor has invalid shape.
        """
        if activations.dim() == 3:
            activations = activations.unsqueeze(0)
        
        if activations.dim() != 4:
            raise ValueError(
                f"Expected 3D or 4D tensor, got {activations.dim()}D"
            )
        
        # Aggregate across channels using mean
        aggregated = activations.mean(dim=1, keepdim=True)
        
        # Interpolate to target resolution
        upsampled = F.interpolate(
            aggregated,
            size=self.resolution,
            mode="bilinear",
            align_corners=False
        )
        
        # Convert to numpy
        heatmap = upsampled.squeeze().cpu().detach().numpy()
        
        if self.normalize:
            heatmap = self._normalize_array(heatmap)
        
        # Apply smoothing
        if self.smoothing > 0:
            heatmap = self._apply_gaussian_smoothing(heatmap)
        
        # Apply colormap
        colored = self._apply_colormap(heatmap)
        
        return colored
    
    def generate_influence_map(
        self,
        piece_positions: torch.Tensor,
        attack_weights: torch.Tensor
    ) -> np.ndarray:
        """Generate influence zone heatmap for pieces.
        
        Creates a visualization showing the combined influence of all
        pieces on the board, weighted by their attack patterns.
        
        Args:
            piece_positions: Binary tensor of shape (12, 8, 8) with piece
                locations for each piece type.
            attack_weights: Weight tensor of shape (12, 8, 8) indicating
                attack strength per square.
                
        Returns:
            Influence heatmap as RGB array.
        """
        combined = (piece_positions * attack_weights).sum(dim=0)
        combined = combined.unsqueeze(0).unsqueeze(0)
        return self.generate(combined)
    
    def generate_attack_vectors(
        self,
        from_squares: List[Tuple[int, int]],
        to_squares: List[Tuple[int, int]],
        weights: Optional[List[float]] = None
    ) -> np.ndarray:
        """Generate attack vector visualization.
        
        Creates a heatmap showing attack lines between squares with
        optional weighting for attack importance.
        
        Args:
            from_squares: List of source square coordinates (row, col).
            to_squares: List of target square coordinates (row, col).
            weights: Optional weights for each attack vector.
            
        Returns:
            Attack vector heatmap as RGB array.
        """
        if weights is None:
            weights = [1.0] * len(from_squares)
        
        heatmap = np.zeros((8, 8), dtype=np.float32)
        
        for (fr, fc), (tr, tc), w in zip(from_squares, to_squares, weights):
            heatmap[fr, fc] += w * 0.5
            heatmap[tr, tc] += w
            
            # Interpolate along the line
            steps = max(abs(tr - fr), abs(tc - fc))
            if steps > 0:
                for i in range(1, steps):
                    r = int(fr + (tr - fr) * i / steps)
                    c = int(fc + (tc - fc) * i / steps)
                    heatmap[r, c] += w * 0.3
        
        tensor = torch.from_numpy(heatmap).unsqueeze(0).unsqueeze(0)
        return self.generate(tensor)
    
    def _normalize_array(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array values to [0, 1] range."""
        min_val = arr.min()
        max_val = arr.max()
        
        if max_val - min_val < 1e-8:
            return np.zeros_like(arr)
        
        return (arr - min_val) / (max_val - min_val)
    
    def _apply_gaussian_smoothing(self, arr: np.ndarray) -> np.ndarray:
        """Apply Gaussian smoothing to array."""
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(arr, sigma=self.smoothing)
    
    def _apply_colormap(self, arr: np.ndarray) -> np.ndarray:
        """Apply colormap to grayscale array."""
        import matplotlib.pyplot as plt
        cmap = plt.get_cmap(self.colormap)
        colored = cmap(arr)
        return (colored[:, :, :3] * 255).astype(np.uint8)
    
    def clear_cache(self) -> None:
        """Clear the internal heatmap cache."""
        self._cache.clear()


def create_positional_heatmap(
    evaluation_scores: torch.Tensor,
    board_mask: Optional[torch.Tensor] = None
) -> np.ndarray:
    """Create a positional strength heatmap.
    
    Utility function for quick heatmap generation from position
    evaluation scores.
    
    Args:
        evaluation_scores: Tensor of shape (8, 8) with per-square scores.
        board_mask: Optional mask to highlight specific squares.
        
    Returns:
        Heatmap as RGB numpy array.
    """
    generator = HeatmapGenerator()
    
    if board_mask is not None:
        evaluation_scores = evaluation_scores * board_mask
    
    scores = evaluation_scores.unsqueeze(0).unsqueeze(0)
    return generator.generate(scores)

"""Heatmap generation for chess board analysis.

Generates visual representations of piece influence zones,
attack vectors, and positional strength across the board.
"""

import torch
import numpy as np
from typing import Optional, Tuple, Dict, Any
from enum import Enum


class HeatmapType(Enum):
    """Types of heatmaps that can be generated."""
    INFLUENCE = "influence"  # Piece influence zones
    ATTACK = "attack"  # Attack vectors
    DEFENSE = "defense"  # Defensive coverage
    MOBILITY = "mobility"  # Piece mobility
    PRESSURE = "pressure"  # Combined pressure map
    MOVE_PROBABILITY = "move_probability"  # Model's move predictions


class HeatmapGenerator:
    """Generates heatmaps for chess position analysis.
    
    Creates visual representations of various board metrics
    including piece influence, attack patterns, and model predictions.
    """
    
    def __init__(self, board_size: int = 8, device: Optional[str] = None):
        """Initialize the heatmap generator.
        
        Args:
            board_size: Size of the chess board (default 8x8)
            device: Torch device for computations
        """
        self.board_size = board_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Color maps for different heatmap types
        self._colormaps = {
            HeatmapType.INFLUENCE: "viridis",
            HeatmapType.ATTACK: "Reds",
            HeatmapType.DEFENSE: "Blues",
            HeatmapType.MOBILITY: "Greens",
            HeatmapType.PRESSURE: "coolwarm",
            HeatmapType.MOVE_PROBABILITY: "plasma",
        }
    
    def generate(
        self,
        model_output: torch.Tensor,
        heatmap_type: HeatmapType = HeatmapType.MOVE_PROBABILITY,
        normalize: bool = True
    ) -> np.ndarray:
        """Generate a heatmap from model output.
        
        Args:
            model_output: Raw output tensor from the model
            heatmap_type: Type of heatmap to generate
            normalize: Whether to normalize values to [0, 1]
            
        Returns:
            8x8 numpy array representing the heatmap
        """
        with torch.no_grad():
            if model_output.dim() > 2:
                # Flatten spatial dimensions if needed
                heatmap = model_output.view(-1, self.board_size, self.board_size)
                heatmap = heatmap.mean(dim=0)  # Average across batch/channels
            else:
                heatmap = model_output.view(self.board_size, self.board_size)
            
            heatmap = heatmap.cpu().numpy()
            
            if normalize:
                heatmap = self._normalize(heatmap)
            
            return heatmap
    
    def generate_influence_map(
        self,
        position_tensor: torch.Tensor,
        piece_weights: Optional[Dict[str, float]] = None
    ) -> np.ndarray:
        """Generate a piece influence heatmap.
        
        Args:
            position_tensor: Board position as tensor (12 x 8 x 8)
            piece_weights: Optional weights for each piece type
            
        Returns:
            8x8 influence heatmap
        """
        if piece_weights is None:
            piece_weights = {
                "pawn": 1.0,
                "knight": 3.0,
                "bishop": 3.0,
                "rook": 5.0,
                "queen": 9.0,
                "king": 0.0,  # King doesn't project influence in same way
            }
        
        weights = torch.tensor(
            [piece_weights[p] for p in ["pawn", "knight", "bishop", "rook", "queen", "king"]] * 2,
            device=self.device
        )
        
        with torch.no_grad():
            position = position_tensor.to(self.device)
            if position.dim() == 3:
                position = position.unsqueeze(0)
            
            # Weight by piece values
            weighted = position * weights.view(1, -1, 1, 1)
            
            # Sum across piece channels
            influence = weighted.sum(dim=1).squeeze()
            
            return self._normalize(influence.cpu().numpy())
    
    def generate_attack_vectors(
        self,
        attack_tensor: torch.Tensor,
        side: str = "white"
    ) -> np.ndarray:
        """Generate attack vector visualization.
        
        Args:
            attack_tensor: Tensor containing attack information
            side: Which side's attacks to visualize
            
        Returns:
            8x8 attack heatmap
        """
        with torch.no_grad():
            attacks = attack_tensor.to(self.device)
            
            if side == "white":
                # First 6 channels are white pieces
                attack_map = attacks[:6].sum(dim=0)
            else:
                # Last 6 channels are black pieces
                attack_map = attacks[6:].sum(dim=0)
            
            return self._normalize(attack_map.cpu().numpy())
    
    def combine_heatmaps(
        self,
        heatmaps: list,
        weights: Optional[list] = None
    ) -> np.ndarray:
        """Combine multiple heatmaps into a single visualization.
        
        Args:
            heatmaps: List of heatmap arrays
            weights: Optional weights for each heatmap
            
        Returns:
            Combined 8x8 heatmap
        """
        if weights is None:
            weights = [1.0] * len(heatmaps)
        
        combined = np.zeros((self.board_size, self.board_size))
        total_weight = sum(weights)
        
        for heatmap, weight in zip(heatmaps, weights):
            combined += heatmap * weight
        
        combined /= total_weight
        return self._normalize(combined)
    
    def to_rgb(
        self,
        heatmap: np.ndarray,
        heatmap_type: HeatmapType = HeatmapType.MOVE_PROBABILITY,
        alpha: float = 0.7
    ) -> np.ndarray:
        """Convert heatmap to RGB image array.
        
        Args:
            heatmap: 8x8 heatmap values
            heatmap_type: Type for colormap selection
            alpha: Transparency value
            
        Returns:
            8x8x4 RGBA array
        """
        try:
            import matplotlib.pyplot as plt
            cmap = plt.get_cmap(self._colormaps[heatmap_type])
            rgba = cmap(heatmap)
            rgba[..., 3] = alpha
            return (rgba * 255).astype(np.uint8)
        except ImportError:
            # Fallback: simple grayscale
            gray = (heatmap * 255).astype(np.uint8)
            rgba = np.stack([gray, gray, gray, np.full_like(gray, int(alpha * 255))], axis=-1)
            return rgba
    
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range."""
        min_val = arr.min()
        max_val = arr.max()
        if max_val - min_val > 1e-8:
            return (arr - min_val) / (max_val - min_val)
        return np.zeros_like(arr)
    
    def get_colormap(self, heatmap_type: HeatmapType) -> str:
        """Get the colormap name for a heatmap type."""
        return self._colormaps[heatmap_type]

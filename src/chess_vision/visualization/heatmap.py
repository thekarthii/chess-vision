"""Heatmap generation for chess board visualization."""

import numpy as np
import torch
from typing import Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure


class HeatmapGenerator:
    """Generates heatmaps for chess board visualization."""
    
    def __init__(
        self,
        colormap: str = "RdYlGn",
        alpha: float = 0.7,
        interpolation: str = "bilinear",
        normalize_method: str = "minmax"
    ):
        self.colormap = colormap
        self.alpha = alpha
        self.interpolation = interpolation
        self.normalize_method = normalize_method
        self._cmap = plt.get_cmap(colormap)
    
    def generate(
        self,
        values: Union[np.ndarray, torch.Tensor],
        normalize: bool = True,
        clip_percentile: Optional[float] = None
    ) -> np.ndarray:
        """Generate heatmap from 8x8 value matrix.
        
        Args:
            values: 8x8 matrix of values
            normalize: Whether to normalize values
            clip_percentile: Optional percentile for outlier clipping
            
        Returns:
            RGBA heatmap array of shape (8, 8, 4)
        """
        if isinstance(values, torch.Tensor):
            values = values.detach().cpu().numpy()
        
        values = np.asarray(values, dtype=np.float64)
        
        if values.shape != (8, 8):
            raise ValueError(f"Expected shape (8, 8), got {values.shape}")
        
        # Handle edge case of all-zero or constant values
        if np.allclose(values, values.flat[0]):
            # Return uniform mid-range color for constant input
            normalized = np.full_like(values, 0.5)
        else:
            if clip_percentile is not None:
                lower = np.percentile(values, clip_percentile)
                upper = np.percentile(values, 100 - clip_percentile)
                values = np.clip(values, lower, upper)
            
            if normalize:
                normalized = self._normalize(values)
            else:
                normalized = values
        
        # Apply colormap
        heatmap = self._cmap(normalized)
        heatmap[..., 3] = self.alpha
        
        return heatmap
    
    def _normalize(self, values: np.ndarray) -> np.ndarray:
        """Normalize values to [0, 1] range."""
        if self.normalize_method == "minmax":
            v_min = np.min(values)
            v_max = np.max(values)
            # Fix: Handle case where min equals max
            if np.isclose(v_min, v_max):
                return np.full_like(values, 0.5)
            return (values - v_min) / (v_max - v_min)
        
        elif self.normalize_method == "symmetric":
            # Normalize symmetrically around zero
            abs_max = np.max(np.abs(values))
            if np.isclose(abs_max, 0):
                return np.full_like(values, 0.5)
            return (values / abs_max + 1) / 2
        
        elif self.normalize_method == "softmax":
            # Apply softmax-style normalization
            exp_values = np.exp(values - np.max(values))
            softmax = exp_values / np.sum(exp_values)
            # Scale to [0, 1] range
            return self._normalize_minmax(softmax)
        
        else:
            raise ValueError(f"Unknown normalization method: {self.normalize_method}")
    
    def _normalize_minmax(self, values: np.ndarray) -> np.ndarray:
        """Helper for minmax normalization."""
        v_min = np.min(values)
        v_max = np.max(values)
        if np.isclose(v_min, v_max):
            return np.full_like(values, 0.5)
        return (values - v_min) / (v_max - v_min)
    
    def generate_influence_map(
        self,
        piece_positions: np.ndarray,
        attack_weights: np.ndarray,
        defense_weights: np.ndarray
    ) -> np.ndarray:
        """Generate influence heatmap showing piece control.
        
        Args:
            piece_positions: 8x8 binary matrix of piece locations
            attack_weights: 8x8 matrix of attack influence
            defense_weights: 8x8 matrix of defense influence
            
        Returns:
            Combined influence heatmap
        """
        # Ensure proper dtype to avoid overflow
        attack_weights = np.asarray(attack_weights, dtype=np.float64)
        defense_weights = np.asarray(defense_weights, dtype=np.float64)
        
        # Net influence: positive = attacking, negative = defending
        net_influence = attack_weights - defense_weights
        
        # Use symmetric normalization for attack/defense balance
        original_method = self.normalize_method
        self.normalize_method = "symmetric"
        heatmap = self.generate(net_influence, normalize=True)
        self.normalize_method = original_method
        
        return heatmap
    
    def generate_move_probability_map(
        self,
        probabilities: np.ndarray,
        source_square: Optional[Tuple[int, int]] = None
    ) -> np.ndarray:
        """Generate heatmap for move probabilities.
        
        Args:
            probabilities: 8x8 matrix of move probabilities
            source_square: Optional (row, col) of the moving piece
            
        Returns:
            Probability heatmap
        """
        probabilities = np.asarray(probabilities, dtype=np.float64)
        
        # Ensure probabilities are valid
        probabilities = np.clip(probabilities, 0, 1)
        
        # Handle case where all probabilities are zero
        if np.sum(probabilities) < 1e-10:
            heatmap = np.zeros((8, 8, 4))
            heatmap[..., 3] = self.alpha * 0.1  # Very transparent
            return heatmap
        
        heatmap = self.generate(probabilities, normalize=True, clip_percentile=1)
        
        # Highlight source square if provided
        if source_square is not None:
            row, col = source_square
            if 0 <= row < 8 and 0 <= col < 8:
                heatmap[row, col] = [0, 0, 1, 0.9]  # Blue for source
        
        return heatmap
    
    def overlay_on_board(
        self,
        board_image: np.ndarray,
        heatmap: np.ndarray
    ) -> np.ndarray:
        """Overlay heatmap on chess board image.
        
        Args:
            board_image: RGB board image
            heatmap: RGBA heatmap from generate()
            
        Returns:
            Composited RGB image
        """
        if board_image.shape[:2] != (8, 8):
            # Resize heatmap to match board
            from scipy.ndimage import zoom
            scale_y = board_image.shape[0] / 8
            scale_x = board_image.shape[1] / 8
            heatmap = zoom(heatmap, (scale_y, scale_x, 1), order=1)
        
        # Alpha compositing
        alpha = heatmap[..., 3:4]
        rgb_heat = heatmap[..., :3]
        
        if board_image.shape[-1] == 4:
            board_rgb = board_image[..., :3]
        else:
            board_rgb = board_image
        
        # Normalize board to [0, 1] if needed
        if board_rgb.max() > 1:
            board_rgb = board_rgb / 255.0
        
        composited = (1 - alpha) * board_rgb + alpha * rgb_heat
        composited = np.clip(composited, 0, 1)
        
        return (composited * 255).astype(np.uint8)
    
    def create_figure(
        self,
        heatmap: np.ndarray,
        title: str = "Chess Heatmap",
        show_colorbar: bool = True,
        square_labels: bool = True
    ) -> Figure:
        """Create matplotlib figure with heatmap.
        
        Args:
            heatmap: RGBA heatmap array
            title: Figure title
            show_colorbar: Whether to show colorbar
            square_labels: Whether to show square labels
            
        Returns:
            Matplotlib Figure object
        """
        fig, ax = plt.subplots(figsize=(8, 8))
        
        # Display heatmap
        im = ax.imshow(
            heatmap,
            interpolation=self.interpolation,
            origin="upper"
        )
        
        if square_labels:
            files = "abcdefgh"
            ranks = "87654321"
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.set_xticklabels(files)
            ax.set_yticklabels(ranks)
        
        if show_colorbar:
            # Create a scalar mappable for the colorbar
            norm = mcolors.Normalize(vmin=0, vmax=1)
            sm = plt.cm.ScalarMappable(cmap=self._cmap, norm=norm)
            sm.set_array([])
            fig.colorbar(sm, ax=ax, shrink=0.8)
        
        ax.set_title(title)
        ax.set_aspect("equal")
        
        return fig


class MultiLayerHeatmap:
    """Manages multiple heatmap layers for complex visualizations."""
    
    def __init__(self):
        self.layers = {}
        self.layer_weights = {}
    
    def add_layer(
        self,
        name: str,
        heatmap: np.ndarray,
        weight: float = 1.0
    ):
        """Add a heatmap layer."""
        self.layers[name] = heatmap
        self.layer_weights[name] = weight
    
    def remove_layer(self, name: str):
        """Remove a heatmap layer."""
        if name in self.layers:
            del self.layers[name]
            del self.layer_weights[name]
    
    def composite(self, method: str = "weighted") -> np.ndarray:
        """Composite all layers into single heatmap.
        
        Args:
            method: Compositing method ('weighted', 'max', 'multiply')
            
        Returns:
            Composited RGBA heatmap
        """
        if not self.layers:
            return np.zeros((8, 8, 4))
        
        layer_list = list(self.layers.values())
        weight_list = [self.layer_weights[k] for k in self.layers.keys()]
        
        if method == "weighted":
            # Normalize weights
            total_weight = sum(weight_list)
            if total_weight < 1e-10:
                return np.zeros((8, 8, 4))
            normalized_weights = [w / total_weight for w in weight_list]
            
            result = np.zeros_like(layer_list[0], dtype=np.float64)
            for layer, weight in zip(layer_list, normalized_weights):
                result += layer * weight
            
        elif method == "max":
            stacked = np.stack(layer_list, axis=0)
            result = np.max(stacked, axis=0)
            
        elif method == "multiply":
            result = np.ones_like(layer_list[0], dtype=np.float64)
            for layer in layer_list:
                result *= layer
            # Renormalize alpha
            result[..., 3] = np.mean([l[..., 3] for l in layer_list], axis=0)
            
        else:
            raise ValueError(f"Unknown compositing method: {method}")
        
        return np.clip(result, 0, 1).astype(np.float32)

"""Attention mechanism visualization for chess model."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple, Dict, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class AttentionVisualizer:
    """Visualizes attention patterns from the chess neural network."""
    
    def __init__(self, board_size: int = 8):
        self.board_size = board_size
        self.square_names = self._generate_square_names()
        
    def _generate_square_names(self) -> List[str]:
        """Generate algebraic notation for all squares."""
        files = 'abcdefgh'
        ranks = '12345678'
        return [f"{f}{r}" for r in ranks for f in files]
    
    def extract_attention_weights(
        self,
        model: torch.nn.Module,
        board_tensor: torch.Tensor,
        layer_name: Optional[str] = None
    ) -> Dict[str, torch.Tensor]:
        """Extract attention weights from model forward pass.
        
        Args:
            model: The chess neural network model
            board_tensor: Input board state tensor
            layer_name: Specific layer to extract (None for all)
            
        Returns:
            Dictionary mapping layer names to attention tensors
        """
        attention_maps = {}
        hooks = []
        
        def create_hook(name: str):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    # Handle attention modules that return (output, weights)
                    if len(output) >= 2 and output[1] is not None:
                        attention_maps[name] = output[1].detach()
                elif hasattr(module, 'attention_weights'):
                    attention_maps[name] = module.attention_weights.detach()
            return hook
        
        for name, module in model.named_modules():
            if layer_name is None or layer_name in name:
                if 'attention' in name.lower() or 'attn' in name.lower():
                    handle = module.register_forward_hook(create_hook(name))
                    hooks.append(handle)
        
        with torch.no_grad():
            model(board_tensor)
        
        for handle in hooks:
            handle.remove()
            
        return attention_maps
    
    def reshape_attention_to_board(
        self,
        attention: torch.Tensor,
        head_idx: Optional[int] = None
    ) -> np.ndarray:
        """Reshape attention tensor to 8x8 board format.
        
        Args:
            attention: Attention tensor of various shapes
            head_idx: Specific attention head to extract (None for average)
            
        Returns:
            8x8 numpy array of attention weights
        """
        # Ensure we're working with numpy
        if isinstance(attention, torch.Tensor):
            attention = attention.cpu().numpy()
        
        # Remove batch dimension if present
        while attention.ndim > 3 and attention.shape[0] == 1:
            attention = attention.squeeze(0)
        
        # Handle different attention shapes
        # Shape: (num_heads, seq_len, seq_len) or (seq_len, seq_len)
        if attention.ndim == 3:
            num_heads = attention.shape[0]
            if head_idx is not None:
                if head_idx >= num_heads:
                    raise ValueError(f"head_idx {head_idx} >= num_heads {num_heads}")
                attention = attention[head_idx]
            else:
                # Average across all heads
                attention = attention.mean(axis=0)
        
        # Now attention should be 2D: (seq_len, seq_len)
        if attention.ndim == 2:
            seq_len = attention.shape[0]
            # Sum attention received by each position
            attention_per_square = attention.sum(axis=0)
            
            # Handle different sequence lengths
            if seq_len == 64:
                # Direct 64-square representation
                board_attention = attention_per_square.reshape(8, 8)
            elif seq_len > 64:
                # Truncate to 64 squares
                board_attention = attention_per_square[:64].reshape(8, 8)
            else:
                # Pad to 64 squares
                padded = np.zeros(64)
                padded[:seq_len] = attention_per_square
                board_attention = padded.reshape(8, 8)
        elif attention.ndim == 1:
            # Already 1D attention per position
            if len(attention) >= 64:
                board_attention = attention[:64].reshape(8, 8)
            else:
                padded = np.zeros(64)
                padded[:len(attention)] = attention
                board_attention = padded.reshape(8, 8)
        else:
            raise ValueError(f"Unexpected attention shape: {attention.shape}")
        
        return board_attention
    
    def visualize_attention(
        self,
        attention: np.ndarray,
        title: str = "Attention Map",
        ax: Optional[plt.Axes] = None,
        cmap: str = 'Reds',
        show_coordinates: bool = True,
        piece_positions: Optional[Dict[str, str]] = None
    ) -> plt.Figure:
        """Visualize attention weights on a chess board.
        
        Args:
            attention: 8x8 array of attention weights
            title: Plot title
            ax: Matplotlib axes (creates new figure if None)
            cmap: Colormap for attention visualization
            show_coordinates: Whether to show file/rank labels
            piece_positions: Optional dict mapping squares to piece symbols
            
        Returns:
            Matplotlib figure
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 10))
        else:
            fig = ax.figure
        
        # Normalize attention for visualization
        if attention.max() > attention.min():
            attention_norm = (attention - attention.min()) / (attention.max() - attention.min())
        else:
            attention_norm = np.zeros_like(attention)
        
        # Draw the board
        for rank in range(8):
            for file in range(8):
                # Base square color
                is_light = (rank + file) % 2 == 0
                base_color = [0.94, 0.85, 0.71] if is_light else [0.71, 0.53, 0.39]
                
                # Blend with attention color
                attention_val = attention_norm[rank, file]
                cmap_obj = plt.cm.get_cmap(cmap)
                attention_color = cmap_obj(attention_val)[:3]
                
                blended = [
                    base_color[i] * (1 - attention_val * 0.7) + attention_color[i] * attention_val * 0.7
                    for i in range(3)
                ]
                
                square = patches.Rectangle(
                    (file, rank), 1, 1,
                    facecolor=blended,
                    edgecolor='black',
                    linewidth=0.5
                )
                ax.add_patch(square)
                
                # Add piece symbols if provided
                if piece_positions:
                    square_name = f"{chr(ord('a') + file)}{rank + 1}"
                    if square_name in piece_positions:
                        ax.text(
                            file + 0.5, rank + 0.5,
                            piece_positions[square_name],
                            ha='center', va='center',
                            fontsize=24, fontweight='bold'
                        )
        
        ax.set_xlim(0, 8)
        ax.set_ylim(0, 8)
        ax.set_aspect('equal')
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        if show_coordinates:
            ax.set_xticks([i + 0.5 for i in range(8)])
            ax.set_xticklabels(list('abcdefgh'))
            ax.set_yticks([i + 0.5 for i in range(8)])
            ax.set_yticklabels([str(i) for i in range(1, 9)])
        else:
            ax.set_xticks([])
            ax.set_yticks([])
        
        return fig
    
    def visualize_multi_head_attention(
        self,
        attention: torch.Tensor,
        num_cols: int = 4,
        title: str = "Multi-Head Attention"
    ) -> plt.Figure:
        """Visualize all attention heads in a grid.
        
        Args:
            attention: Attention tensor with shape (num_heads, seq_len, seq_len)
            num_cols: Number of columns in the grid
            title: Overall figure title
            
        Returns:
            Matplotlib figure
        """
        if isinstance(attention, torch.Tensor):
            attention = attention.cpu().numpy()
        
        # Handle batch dimension
        while attention.ndim > 3 and attention.shape[0] == 1:
            attention = attention.squeeze(0)
        
        if attention.ndim != 3:
            raise ValueError(f"Expected 3D attention tensor, got shape {attention.shape}")
        
        num_heads = attention.shape[0]
        num_rows = (num_heads + num_cols - 1) // num_cols
        
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(4 * num_cols, 4 * num_rows))
        axes = np.atleast_2d(axes)
        
        for head_idx in range(num_heads):
            row = head_idx // num_cols
            col = head_idx % num_cols
            ax = axes[row, col]
            
            board_attention = self.reshape_attention_to_board(attention, head_idx=head_idx)
            self.visualize_attention(
                board_attention,
                title=f"Head {head_idx + 1}",
                ax=ax,
                show_coordinates=False
            )
        
        # Hide unused subplots
        for idx in range(num_heads, num_rows * num_cols):
            row = idx // num_cols
            col = idx % num_cols
            axes[row, col].axis('off')
        
        fig.suptitle(title, fontsize=16, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def get_top_attended_squares(
        self,
        attention: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[str, float]]:
        """Get the top-k most attended squares.
        
        Args:
            attention: 8x8 attention array
            top_k: Number of top squares to return
            
        Returns:
            List of (square_name, attention_value) tuples
        """
        flat_attention = attention.flatten()
        top_indices = np.argsort(flat_attention)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            square_name = self.square_names[idx]
            results.append((square_name, float(flat_attention[idx])))
        
        return results

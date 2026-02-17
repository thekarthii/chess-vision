"""Attention mechanism visualization for chess model analysis."""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from dataclasses import dataclass


@dataclass
class AttentionHead:
    """Represents a single attention head's weights."""
    name: str
    weights: np.ndarray
    layer_index: int
    head_index: int


class AttentionVisualizer:
    """Visualizes attention patterns from the chess neural network."""
    
    def __init__(self, board_size: int = 8, figure_size: Tuple[int, int] = (10, 10)):
        self.board_size = board_size
        self.figure_size = figure_size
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
        layer_names: Optional[List[str]] = None
    ) -> Dict[str, AttentionHead]:
        """Extract attention weights from model forward pass."""
        attention_weights = {}
        hooks = []
        
        def create_hook(name: str, layer_idx: int):
            def hook(module, input, output):
                if isinstance(output, tuple):
                    # Handle multi-output attention layers
                    attn_output = output[1] if len(output) > 1 else output[0]
                else:
                    attn_output = output
                
                if hasattr(module, 'attention_weights'):
                    weights = module.attention_weights
                elif isinstance(attn_output, torch.Tensor):
                    weights = attn_output
                else:
                    return
                
                # Ensure weights are properly shaped for 8x8 board
                weights_np = weights.detach().cpu().numpy()
                
                # Handle different tensor shapes
                if weights_np.ndim == 4:  # (batch, heads, seq, seq)
                    batch_size, num_heads, seq_len, _ = weights_np.shape
                    for h in range(num_heads):
                        head_weights = weights_np[0, h]  # Take first batch
                        # Reshape if sequence length doesn't match 64
                        if seq_len != 64:
                            head_weights = self._reshape_attention_to_board(head_weights, seq_len)
                        attention_weights[f"{name}_head_{h}"] = AttentionHead(
                            name=f"{name}_head_{h}",
                            weights=head_weights,
                            layer_index=layer_idx,
                            head_index=h
                        )
                elif weights_np.ndim == 3:  # (batch, seq, seq)
                    head_weights = weights_np[0]
                    if head_weights.shape[0] != 64:
                        head_weights = self._reshape_attention_to_board(head_weights, head_weights.shape[0])
                    attention_weights[f"{name}_head_0"] = AttentionHead(
                        name=f"{name}_head_0",
                        weights=head_weights,
                        layer_index=layer_idx,
                        head_index=0
                    )
                elif weights_np.ndim == 2:  # (seq, seq)
                    if weights_np.shape[0] != 64:
                        weights_np = self._reshape_attention_to_board(weights_np, weights_np.shape[0])
                    attention_weights[f"{name}_head_0"] = AttentionHead(
                        name=f"{name}_head_0",
                        weights=weights_np,
                        layer_index=layer_idx,
                        head_index=0
                    )
            return hook
        
        # Register hooks on attention layers
        layer_idx = 0
        for name, module in model.named_modules():
            if layer_names and name not in layer_names:
                continue
            if 'attention' in name.lower() or 'attn' in name.lower():
                hook = module.register_forward_hook(create_hook(name, layer_idx))
                hooks.append(hook)
                layer_idx += 1
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            _ = model(board_tensor)
        
        # Clean up hooks
        for hook in hooks:
            hook.remove()
        
        return attention_weights
    
    def _reshape_attention_to_board(
        self,
        weights: np.ndarray,
        original_seq_len: int
    ) -> np.ndarray:
        """Reshape attention weights to match 8x8 board dimensions."""
        target_size = 64
        
        if original_seq_len == target_size:
            return weights
        
        # Handle case where we need to interpolate
        if original_seq_len < target_size:
            # Upsample using bilinear interpolation
            from scipy import ndimage
            scale_factor = target_size / original_seq_len
            reshaped = ndimage.zoom(weights, (scale_factor, scale_factor), order=1)
            # Ensure exact size
            reshaped = reshaped[:target_size, :target_size]
        else:
            # Downsample by averaging
            factor = original_seq_len // target_size
            if factor * target_size == original_seq_len:
                reshaped = weights.reshape(target_size, factor, target_size, factor).mean(axis=(1, 3))
            else:
                # Use interpolation for non-divisible sizes
                from scipy import ndimage
                scale_factor = target_size / original_seq_len
                reshaped = ndimage.zoom(weights, (scale_factor, scale_factor), order=1)
                reshaped = reshaped[:target_size, :target_size]
        
        return reshaped
    
    def visualize_attention_map(
        self,
        attention_head: AttentionHead,
        source_square: Optional[str] = None,
        ax: Optional[plt.Axes] = None,
        cmap: str = 'Blues',
        show_labels: bool = True
    ) -> plt.Figure:
        """Visualize attention weights as a heatmap on the chess board."""
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figure_size)
        else:
            fig = ax.figure
        
        weights = attention_head.weights
        
        # Ensure weights are 64x64
        if weights.shape != (64, 64):
            weights = self._reshape_attention_to_board(weights, weights.shape[0])
        
        if source_square:
            # Show attention from a specific square
            square_idx = self.square_names.index(source_square)
            attention_from_square = weights[square_idx].reshape(8, 8)
            im = ax.imshow(attention_from_square, cmap=cmap, aspect='equal')
            ax.set_title(f"Attention from {source_square} - {attention_head.name}")
        else:
            # Show aggregated attention (mean across all source squares)
            aggregated = weights.mean(axis=0).reshape(8, 8)
            im = ax.imshow(aggregated, cmap=cmap, aspect='equal')
            ax.set_title(f"Aggregated Attention - {attention_head.name}")
        
        if show_labels:
            ax.set_xticks(range(8))
            ax.set_yticks(range(8))
            ax.set_xticklabels(list('abcdefgh'))
            ax.set_yticklabels(list('12345678'))
        
        plt.colorbar(im, ax=ax, shrink=0.8)
        
        return fig
    
    def visualize_multi_head_attention(
        self,
        attention_heads: List[AttentionHead],
        source_square: Optional[str] = None,
        cols: int = 4
    ) -> plt.Figure:
        """Visualize multiple attention heads in a grid."""
        n_heads = len(attention_heads)
        rows = (n_heads + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
        axes = np.array(axes).flatten() if n_heads > 1 else [axes]
        
        for idx, head in enumerate(attention_heads):
            self.visualize_attention_map(
                head,
                source_square=source_square,
                ax=axes[idx],
                show_labels=False
            )
        
        # Hide unused subplots
        for idx in range(n_heads, len(axes)):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def create_attention_flow(
        self,
        attention_head: AttentionHead,
        threshold: float = 0.1,
        top_k: int = 10
    ) -> Dict[str, List[Tuple[str, float]]]:
        """Create a flow graph showing strongest attention connections."""
        weights = attention_head.weights
        
        # Ensure proper shape
        if weights.shape != (64, 64):
            weights = self._reshape_attention_to_board(weights, weights.shape[0])
        
        flow = {}
        
        for src_idx, src_square in enumerate(self.square_names):
            connections = []
            for tgt_idx, tgt_square in enumerate(self.square_names):
                weight = weights[src_idx, tgt_idx]
                if weight > threshold:
                    connections.append((tgt_square, float(weight)))
            
            # Sort by weight and keep top_k
            connections.sort(key=lambda x: x[1], reverse=True)
            flow[src_square] = connections[:top_k]
        
        return flow
    
    def highlight_piece_attention(
        self,
        attention_head: AttentionHead,
        piece_squares: List[str],
        ax: Optional[plt.Axes] = None
    ) -> plt.Figure:
        """Highlight attention patterns for specific pieces."""
        if ax is None:
            fig, ax = plt.subplots(figsize=self.figure_size)
        else:
            fig = ax.figure
        
        weights = attention_head.weights
        
        # Ensure proper shape
        if weights.shape != (64, 64):
            weights = self._reshape_attention_to_board(weights, weights.shape[0])
        
        # Aggregate attention from piece squares
        piece_indices = [self.square_names.index(sq) for sq in piece_squares]
        aggregated = weights[piece_indices].mean(axis=0).reshape(8, 8)
        
        im = ax.imshow(aggregated, cmap='Reds', aspect='equal')
        
        # Highlight piece positions
        for square in piece_squares:
            idx = self.square_names.index(square)
            row, col = idx // 8, idx % 8
            rect = patches.Rectangle(
                (col - 0.5, row - 0.5), 1, 1,
                linewidth=3, edgecolor='blue', facecolor='none'
            )
            ax.add_patch(rect)
        
        ax.set_xticks(range(8))
        ax.set_yticks(range(8))
        ax.set_xticklabels(list('abcdefgh'))
        ax.set_yticklabels(list('12345678'))
        ax.set_title(f"Attention from pieces: {', '.join(piece_squares)}")
        
        plt.colorbar(im, ax=ax, shrink=0.8)
        
        return fig

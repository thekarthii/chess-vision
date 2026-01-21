"""Attention mechanism visualization for chess model.

Reveals which squares and pieces the model focuses on
during decision-making through attention weight analysis.
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, List, Tuple, Dict, Any
from dataclasses import dataclass


@dataclass
class AttentionHead:
    """Represents a single attention head's output."""
    weights: np.ndarray  # Attention weights matrix
    head_index: int
    layer_index: int
    
    @property
    def shape(self) -> Tuple[int, ...]:
        return self.weights.shape


@dataclass  
class AttentionResult:
    """Complete attention analysis result."""
    heads: List[AttentionHead]
    combined_attention: np.ndarray
    source_squares: Optional[np.ndarray] = None
    target_squares: Optional[np.ndarray] = None


class AttentionVisualizer:
    """Visualizes attention patterns from the chess model.
    
    Extracts and processes attention weights to show which
    board regions the model considers most important.
    """
    
    def __init__(self, board_size: int = 8, device: Optional[str] = None):
        """Initialize the attention visualizer.
        
        Args:
            board_size: Size of the chess board
            device: Torch device for computations
        """
        self.board_size = board_size
        self.num_squares = board_size * board_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._attention_hooks = []
        self._captured_attention = []
    
    def register_hooks(self, model: torch.nn.Module) -> None:
        """Register forward hooks to capture attention weights.
        
        Args:
            model: The chess model to hook into
        """
        self.clear_hooks()
        
        for name, module in model.named_modules():
            if 'attention' in name.lower() or 'attn' in name.lower():
                hook = module.register_forward_hook(self._attention_hook)
                self._attention_hooks.append(hook)
    
    def clear_hooks(self) -> None:
        """Remove all registered hooks."""
        for hook in self._attention_hooks:
            hook.remove()
        self._attention_hooks = []
        self._captured_attention = []
    
    def _attention_hook(
        self,
        module: torch.nn.Module,
        input: Tuple[torch.Tensor, ...],
        output: Any
    ) -> None:
        """Hook function to capture attention weights."""
        if isinstance(output, tuple):
            # Some attention layers return (output, attention_weights)
            if len(output) > 1 and isinstance(output[1], torch.Tensor):
                self._captured_attention.append(output[1].detach())
        elif hasattr(module, 'attention_weights'):
            self._captured_attention.append(module.attention_weights.detach())
    
    def extract_attention(
        self,
        model: torch.nn.Module,
        position_tensor: torch.Tensor
    ) -> AttentionResult:
        """Extract attention weights for a given position.
        
        Args:
            model: The chess model
            position_tensor: Board position tensor
            
        Returns:
            AttentionResult containing all attention information
        """
        self._captured_attention = []
        self.register_hooks(model)
        
        with torch.no_grad():
            position = position_tensor.to(self.device)
            if position.dim() == 3:
                position = position.unsqueeze(0)
            
            # Forward pass to capture attention
            _ = model(position)
        
        heads = []
        for layer_idx, attn_weights in enumerate(self._captured_attention):
            attn_np = attn_weights.cpu().numpy()
            
            # Handle multi-head attention
            if attn_np.ndim == 4:  # (batch, heads, seq, seq)
                for head_idx in range(attn_np.shape[1]):
                    heads.append(AttentionHead(
                        weights=attn_np[0, head_idx],
                        head_index=head_idx,
                        layer_index=layer_idx
                    ))
            elif attn_np.ndim == 3:  # (batch, seq, seq)
                heads.append(AttentionHead(
                    weights=attn_np[0],
                    head_index=0,
                    layer_index=layer_idx
                ))
        
        combined = self._combine_attention_heads(heads)
        self.clear_hooks()
        
        return AttentionResult(
            heads=heads,
            combined_attention=combined
        )
    
    def _combine_attention_heads(
        self,
        heads: List[AttentionHead],
        method: str = "mean"
    ) -> np.ndarray:
        """Combine multiple attention heads into single visualization.
        
        Args:
            heads: List of attention heads
            method: Combination method ('mean', 'max', 'weighted')
            
        Returns:
            Combined attention matrix
        """
        if not heads:
            return np.zeros((self.num_squares, self.num_squares))
        
        # Resize all attention matrices to board dimensions
        resized = []
        for head in heads:
            attn = head.weights
            if attn.shape[0] != self.num_squares:
                # Interpolate to 64x64
                attn_tensor = torch.from_numpy(attn).unsqueeze(0).unsqueeze(0)
                attn_tensor = F.interpolate(
                    attn_tensor,
                    size=(self.num_squares, self.num_squares),
                    mode='bilinear',
                    align_corners=False
                )
                attn = attn_tensor.squeeze().numpy()
            resized.append(attn)
        
        stacked = np.stack(resized, axis=0)
        
        if method == "mean":
            return stacked.mean(axis=0)
        elif method == "max":
            return stacked.max(axis=0)
        else:
            return stacked.mean(axis=0)
    
    def attention_to_board(
        self,
        attention: np.ndarray,
        source_square: Optional[int] = None
    ) -> np.ndarray:
        """Convert attention matrix to board heatmap.
        
        Args:
            attention: Attention weight matrix (64x64 or similar)
            source_square: If provided, show attention from this square
            
        Returns:
            8x8 heatmap array
        """
        if source_square is not None:
            # Show attention from specific square to all others
            if attention.shape[0] >= self.num_squares:
                row_attention = attention[source_square]
            else:
                # Interpolate
                scale = attention.shape[0] / self.num_squares
                scaled_idx = int(source_square * scale)
                row_attention = attention[scaled_idx]
            
            if len(row_attention) != self.num_squares:
                row_attention = np.interp(
                    np.linspace(0, 1, self.num_squares),
                    np.linspace(0, 1, len(row_attention)),
                    row_attention
                )
            
            return row_attention.reshape(self.board_size, self.board_size)
        else:
            # Show overall attention importance per square
            if attention.shape[0] == self.num_squares:
                importance = attention.sum(axis=1) + attention.sum(axis=0)
            else:
                # Resize and compute importance
                attn_tensor = torch.from_numpy(attention).unsqueeze(0).unsqueeze(0)
                attn_tensor = F.interpolate(
                    attn_tensor.float(),
                    size=(self.num_squares, self.num_squares),
                    mode='bilinear',
                    align_corners=False
                )
                attn_resized = attn_tensor.squeeze().numpy()
                importance = attn_resized.sum(axis=1) + attn_resized.sum(axis=0)
            
            return self._normalize(importance.reshape(self.board_size, self.board_size))
    
    def get_top_attention_squares(
        self,
        attention: np.ndarray,
        top_k: int = 5
    ) -> List[Tuple[int, int, float]]:
        """Get the squares with highest attention.
        
        Args:
            attention: Attention matrix or board heatmap
            top_k: Number of top squares to return
            
        Returns:
            List of (row, col, attention_value) tuples
        """
        if attention.shape == (self.board_size, self.board_size):
            board_attention = attention
        else:
            board_attention = self.attention_to_board(attention)
        
        flat_indices = np.argsort(board_attention.flatten())[::-1][:top_k]
        
        results = []
        for idx in flat_indices:
            row = idx // self.board_size
            col = idx % self.board_size
            value = board_attention[row, col]
            results.append((row, col, float(value)))
        
        return results
    
    def visualize_head(
        self,
        head: AttentionHead,
        source_square: Optional[int] = None
    ) -> np.ndarray:
        """Create visualization for a single attention head.
        
        Args:
            head: The attention head to visualize
            source_square: Optional source square to focus on
            
        Returns:
            8x8 heatmap array
        """
        return self.attention_to_board(head.weights, source_square)
    
    def _normalize(self, arr: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range."""
        min_val = arr.min()
        max_val = arr.max()
        if max_val - min_val > 1e-8:
            return (arr - min_val) / (max_val - min_val)
        return np.zeros_like(arr)
    
    @staticmethod
    def square_to_algebraic(row: int, col: int) -> str:
        """Convert row, col to algebraic notation."""
        file = chr(ord('a') + col)
        rank = str(8 - row)
        return f"{file}{rank}"
    
    @staticmethod
    def algebraic_to_square(notation: str) -> Tuple[int, int]:
        """Convert algebraic notation to row, col."""
        col = ord(notation[0]) - ord('a')
        row = 8 - int(notation[1])
        return row, col

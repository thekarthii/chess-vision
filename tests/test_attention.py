"""Tests for attention visualization module."""

import pytest
import torch
import numpy as np

from chess_vision.visualization.attention import AttentionVisualizer


class TestAttentionVisualizer:
    """Test cases for AttentionVisualizer."""
    
    @pytest.fixture
    def visualizer(self):
        return AttentionVisualizer()
    
    def test_generate_square_names(self, visualizer):
        """Test square name generation."""
        names = visualizer.square_names
        assert len(names) == 64
        assert names[0] == 'a1'
        assert names[7] == 'h1'
        assert names[63] == 'h8'
    
    def test_reshape_attention_2d(self, visualizer):
        """Test reshaping 2D attention tensor."""
        attention = torch.randn(64, 64)
        result = visualizer.reshape_attention_to_board(attention)
        
        assert result.shape == (8, 8)
        assert isinstance(result, np.ndarray)
    
    def test_reshape_attention_3d(self, visualizer):
        """Test reshaping 3D attention tensor (multi-head)."""
        attention = torch.randn(8, 64, 64)  # 8 heads
        result = visualizer.reshape_attention_to_board(attention)
        
        assert result.shape == (8, 8)
    
    def test_reshape_attention_3d_specific_head(self, visualizer):
        """Test extracting specific attention head."""
        attention = torch.randn(8, 64, 64)
        result = visualizer.reshape_attention_to_board(attention, head_idx=3)
        
        assert result.shape == (8, 8)
    
    def test_reshape_attention_with_batch(self, visualizer):
        """Test handling batch dimension."""
        attention = torch.randn(1, 8, 64, 64)  # batch=1, heads=8
        result = visualizer.reshape_attention_to_board(attention)
        
        assert result.shape == (8, 8)
    
    def test_reshape_attention_invalid_head(self, visualizer):
        """Test error on invalid head index."""
        attention = torch.randn(4, 64, 64)  # 4 heads
        
        with pytest.raises(ValueError, match="head_idx"):
            visualizer.reshape_attention_to_board(attention, head_idx=10)
    
    def test_reshape_attention_1d(self, visualizer):
        """Test reshaping 1D attention."""
        attention = torch.randn(64)
        result = visualizer.reshape_attention_to_board(attention)
        
        assert result.shape == (8, 8)
    
    def test_reshape_attention_padded(self, visualizer):
        """Test padding for shorter sequences."""
        attention = torch.randn(32, 32)  # Shorter sequence
        result = visualizer.reshape_attention_to_board(attention)
        
        assert result.shape == (8, 8)
    
    def test_get_top_attended_squares(self, visualizer):
        """Test getting top attended squares."""
        attention = np.zeros((8, 8))
        attention[4, 4] = 1.0  # e5
        attention[3, 3] = 0.8  # d4
        attention[0, 0] = 0.5  # a1
        
        top_squares = visualizer.get_top_attended_squares(attention, top_k=3)
        
        assert len(top_squares) == 3
        assert top_squares[0][0] == 'e5'
        assert top_squares[0][1] == 1.0
        assert top_squares[1][0] == 'd4'
    
    def test_visualize_attention_returns_figure(self, visualizer):
        """Test that visualization returns a matplotlib figure."""
        import matplotlib.pyplot as plt
        
        attention = np.random.rand(8, 8)
        fig = visualizer.visualize_attention(attention)
        
        assert fig is not None
        plt.close(fig)
    
    def test_visualize_attention_uniform(self, visualizer):
        """Test visualization with uniform attention (edge case)."""
        import matplotlib.pyplot as plt
        
        attention = np.ones((8, 8)) * 0.5
        fig = visualizer.visualize_attention(attention)
        
        assert fig is not None
        plt.close(fig)

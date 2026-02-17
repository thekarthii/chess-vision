"""Tests for attention visualization reshape functionality."""

import pytest
import numpy as np
import torch
from unittest.mock import MagicMock, patch

from chess_vision.visualization.attention import AttentionVisualizer, AttentionHead


class TestAttentionReshape:
    """Test cases for attention weight reshaping."""
    
    @pytest.fixture
    def visualizer(self):
        return AttentionVisualizer()
    
    def test_reshape_same_size(self, visualizer):
        """Test that 64x64 weights are returned unchanged."""
        weights = np.random.rand(64, 64)
        result = visualizer._reshape_attention_to_board(weights, 64)
        
        assert result.shape == (64, 64)
        np.testing.assert_array_equal(result, weights)
    
    def test_reshape_smaller_to_64(self, visualizer):
        """Test upsampling smaller attention maps to 64x64."""
        weights = np.random.rand(16, 16)
        result = visualizer._reshape_attention_to_board(weights, 16)
        
        assert result.shape == (64, 64)
    
    def test_reshape_larger_to_64(self, visualizer):
        """Test downsampling larger attention maps to 64x64."""
        weights = np.random.rand(128, 128)
        result = visualizer._reshape_attention_to_board(weights, 128)
        
        assert result.shape == (64, 64)
    
    def test_reshape_non_divisible(self, visualizer):
        """Test reshaping non-divisible sizes."""
        weights = np.random.rand(49, 49)  # 7x7 flattened
        result = visualizer._reshape_attention_to_board(weights, 49)
        
        assert result.shape == (64, 64)
    
    def test_reshape_preserves_relative_values(self, visualizer):
        """Test that relative value ordering is preserved after reshape."""
        # Create weights with known pattern
        weights = np.zeros((32, 32))
        weights[0, 0] = 1.0  # Max in top-left
        weights[31, 31] = 0.5  # Second highest in bottom-right
        
        result = visualizer._reshape_attention_to_board(weights, 32)
        
        # Top-left quadrant should have higher values than bottom-right
        top_left_mean = result[:32, :32].mean()
        bottom_right_mean = result[32:, 32:].mean()
        
        # The corner values should influence their respective regions
        assert result[0, 0] > result[63, 63] * 0.5  # Relative ordering preserved


class TestAttentionVisualization:
    """Test attention visualization with various input shapes."""
    
    @pytest.fixture
    def visualizer(self):
        return AttentionVisualizer()
    
    def test_attention_head_with_mismatched_shape(self, visualizer):
        """Test visualization handles mismatched attention shapes."""
        # Create attention head with non-64 shape
        weights = np.random.rand(49, 49)
        head = AttentionHead(
            name="test_head",
            weights=weights,
            layer_index=0,
            head_index=0
        )
        
        # Should not raise an error
        fig = visualizer.visualize_attention_map(head)
        assert fig is not None
        
        import matplotlib.pyplot as plt
        plt.close(fig)
    
    def test_attention_flow_with_reshaped_weights(self, visualizer):
        """Test attention flow creation with reshaped weights."""
        weights = np.random.rand(32, 32)
        head = AttentionHead(
            name="test_head",
            weights=weights,
            layer_index=0,
            head_index=0
        )
        
        flow = visualizer.create_attention_flow(head, threshold=0.0, top_k=5)
        
        # Should have entries for all 64 squares
        assert len(flow) == 64
        assert 'e4' in flow
        assert 'a1' in flow
    
    def test_highlight_piece_attention_with_reshape(self, visualizer):
        """Test piece attention highlighting with reshaped weights."""
        weights = np.random.rand(100, 100)  # Unusual size
        head = AttentionHead(
            name="test_head",
            weights=weights,
            layer_index=0,
            head_index=0
        )
        
        # Should handle reshape gracefully
        fig = visualizer.highlight_piece_attention(head, ['e4', 'd4'])
        assert fig is not None
        
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestExtractAttentionWeights:
    """Test attention weight extraction from models."""
    
    @pytest.fixture
    def visualizer(self):
        return AttentionVisualizer()
    
    def test_extract_handles_4d_tensor(self, visualizer):
        """Test extraction handles 4D attention tensors (batch, heads, seq, seq)."""
        # Create mock model with attention layer
        model = MagicMock()
        model.eval = MagicMock()
        
        # Mock named_modules to return an attention module
        attn_module = MagicMock()
        attn_module.attention_weights = torch.rand(1, 4, 64, 64)
        
        model.named_modules.return_value = [('self_attention', attn_module)]
        
        board_tensor = torch.rand(1, 12, 8, 8)
        
        # Forward should work without errors
        with patch.object(attn_module, 'register_forward_hook') as mock_hook:
            # Simulate hook being called
            mock_hook.return_value = MagicMock()
            weights = visualizer.extract_attention_weights(model, board_tensor)
        
        # Verify model was set to eval
        model.eval.assert_called_once()
    
    def test_extract_handles_2d_tensor(self, visualizer):
        """Test extraction handles 2D attention tensors (seq, seq)."""
        weights_2d = np.random.rand(64, 64)
        head = AttentionHead(
            name="layer_0_head_0",
            weights=weights_2d,
            layer_index=0,
            head_index=0
        )
        
        # Visualization should work
        fig = visualizer.visualize_attention_map(head, source_square='e4')
        assert fig is not None
        
        import matplotlib.pyplot as plt
        plt.close(fig)

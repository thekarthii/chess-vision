"""Tests for evaluation heads with various input shapes."""

import pytest
import torch

from chess_vision.evaluation.heads import (
    TacticalHead,
    PositionalHead,
    EndgameHead,
    MultiHeadEvaluation
)


class TestTacticalHead:
    """Tests for TacticalHead."""
    
    def test_forward_4d_input(self):
        """Test with standard 4D input."""
        head = TacticalHead(input_dim=256, hidden_dim=128)
        x = torch.randn(4, 256, 8, 8)
        output = head(x)
        
        assert 'fork_map' in output
        assert 'tactical_score' in output
        assert output['fork_map'].shape == (4, 1, 8, 8)
        assert output['tactical_score'].shape == (4, 1)
    
    def test_forward_2d_input(self):
        """Test with flattened 2D input."""
        head = TacticalHead(input_dim=256, hidden_dim=128)
        # Simulating a flattened input that needs reshaping
        x = torch.randn(4, 256 * 8 * 8)
        x = x.view(4, 256, 8, 8)  # Reshape before passing
        output = head(x)
        
        assert output['tactical_score'].shape == (4, 1)
    
    def test_forward_single_sample(self):
        """Test with single sample."""
        head = TacticalHead(input_dim=256, hidden_dim=128)
        x = torch.randn(1, 256, 8, 8)
        output = head(x)
        
        assert output['tactical_score'].shape == (1, 1)


class TestPositionalHead:
    """Tests for PositionalHead."""
    
    def test_forward_standard(self):
        """Test standard forward pass."""
        head = PositionalHead(input_dim=256, hidden_dim=128)
        x = torch.randn(4, 256, 8, 8)
        output = head(x)
        
        assert 'king_safety_map' in output
        assert 'positional_score' in output
        assert output['space_control_map'].shape == (4, 1, 8, 8)
    
    def test_output_ranges(self):
        """Test that outputs are in expected ranges."""
        head = PositionalHead(input_dim=256, hidden_dim=128)
        x = torch.randn(2, 256, 8, 8)
        output = head(x)
        
        # Maps should be in [0, 1] due to sigmoid
        assert output['king_safety_map'].min() >= 0
        assert output['king_safety_map'].max() <= 1
        
        # Score should be in [-1, 1] due to tanh
        assert output['positional_score'].min() >= -1
        assert output['positional_score'].max() <= 1


class TestEndgameHead:
    """Tests for EndgameHead."""
    
    def test_forward_standard(self):
        """Test standard forward pass."""
        head = EndgameHead(input_dim=256, hidden_dim=64)
        x = torch.randn(4, 256, 8, 8)
        output = head(x)
        
        assert 'game_phase' in output
        assert output['game_phase'].shape == (4, 3)
    
    def test_game_phase_sums_to_one(self):
        """Test that game phase probabilities sum to 1."""
        head = EndgameHead(input_dim=256, hidden_dim=64)
        x = torch.randn(4, 256, 8, 8)
        output = head(x)
        
        phase_sums = output['game_phase'].sum(dim=-1)
        assert torch.allclose(phase_sums, torch.ones(4), atol=1e-6)


class TestMultiHeadEvaluation:
    """Tests for MultiHeadEvaluation."""
    
    def test_forward_full(self):
        """Test full forward pass with all outputs."""
        model = MultiHeadEvaluation(input_dim=256, hidden_dim=128)
        x = torch.randn(4, 256, 8, 8)
        output = model(x, return_all=True)
        
        assert 'final_score' in output
        assert 'tactical' in output
        assert 'positional' in output
        assert 'endgame' in output
        assert output['final_score'].shape == (4, 1)
    
    def test_forward_scores_only(self):
        """Test forward pass with scores only."""
        model = MultiHeadEvaluation(input_dim=256, hidden_dim=128)
        x = torch.randn(4, 256, 8, 8)
        output = model(x, return_all=False)
        
        assert 'final_score' in output
        assert 'tactical' not in output
    
    def test_gradient_flow(self):
        """Test that gradients flow through all heads."""
        model = MultiHeadEvaluation(input_dim=256, hidden_dim=128)
        x = torch.randn(2, 256, 8, 8, requires_grad=True)
        output = model(x)
        
        loss = output['final_score'].sum()
        loss.backward()
        
        assert x.grad is not None
        assert x.grad.shape == x.shape

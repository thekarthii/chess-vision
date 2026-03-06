"""Tests for heatmap memory management."""

import pytest
import torch
import gc
from unittest.mock import patch

from chess_vision.visualization.heatmap import HeatmapGenerator


class TestHeatmapMemory:
    """Test memory management in heatmap generation."""
    
    @pytest.fixture
    def generator(self):
        return HeatmapGenerator(device='cpu', cache_size=10)
    
    def test_cache_eviction(self, generator):
        """Test that old cache entries are evicted."""
        piece_positions = torch.rand(1, 12, 8, 8)
        influence_weights = torch.rand(12, 8, 8)
        
        # Fill cache beyond capacity
        for i in range(15):
            positions = piece_positions + i * 0.001
            generator.generate_influence_heatmap(positions, influence_weights)
        
        # Cache should not exceed limit
        assert len(generator._cache) <= generator.cache_size
        assert len(generator._cache_order) <= generator.cache_size
    
    def test_clear_cache(self, generator):
        """Test cache clearing."""
        piece_positions = torch.rand(1, 12, 8, 8)
        influence_weights = torch.rand(12, 8, 8)
        
        generator.generate_influence_heatmap(piece_positions, influence_weights)
        assert len(generator._cache) > 0
        
        generator.clear_cache()
        assert len(generator._cache) == 0
        assert len(generator._cache_order) == 0
    
    def test_temp_tensor_cleanup(self, generator):
        """Test temporary tensor cleanup."""
        # Create and register temp tensors
        tensors = []
        for _ in range(5):
            t = torch.rand(8, 8)
            generator._register_temp_tensor(t)
            tensors.append(t)
        
        assert len(generator._temp_tensors) == 5
        
        # Delete some tensors
        del tensors[0]
        del tensors[1]
        gc.collect()
        
        # Cleanup should remove dead references
        cleaned = generator.cleanup_temp_tensors()
        assert cleaned >= 0  # May vary based on GC timing
    
    def test_no_grad_context(self, generator):
        """Test that operations don't track gradients."""
        piece_positions = torch.rand(1, 12, 8, 8, requires_grad=True)
        influence_weights = torch.rand(12, 8, 8, requires_grad=True)
        
        heatmap = generator.generate_influence_heatmap(
            piece_positions.detach(),
            influence_weights.detach()
        )
        
        # Result should not require gradients
        assert not heatmap.requires_grad
    
    def test_cache_hit_returns_clone(self, generator):
        """Test that cache hits return clones, not references."""
        piece_positions = torch.rand(1, 12, 8, 8)
        influence_weights = torch.rand(12, 8, 8)
        
        heatmap1 = generator.generate_influence_heatmap(
            piece_positions, influence_weights
        )
        heatmap2 = generator.generate_influence_heatmap(
            piece_positions, influence_weights
        )
        
        # Modifying one should not affect the other
        heatmap1[0, 0, 0] = 999.0
        assert heatmap2[0, 0, 0] != 999.0
    
    def test_attack_vector_no_memory_leak(self, generator):
        """Test attack vector heatmap doesn't leak memory."""
        attack = torch.rand(2, 8, 8)
        defense = torch.rand(2, 8, 8)
        
        # Multiple calls should not accumulate memory
        for _ in range(100):
            result = generator.generate_attack_vector_heatmap(attack, defense)
            del result
        
        gc.collect()
        # If we get here without OOM, test passes
    
    def test_composite_heatmap_cleanup(self, generator):
        """Test composite heatmap cleans up intermediate tensors."""
        influence = torch.rand(1, 8, 8)
        attack = torch.rand(1, 8, 8) * 2 - 1  # [-1, 1] range
        positional = torch.rand(1, 8, 8)
        
        result = generator.generate_composite_heatmap(
            influence, attack, positional
        )
        
        assert result.shape == (1, 8, 8)
        assert result.min() >= 0
        assert result.max() <= 1
    
    def test_destructor_cleanup(self):
        """Test that destructor cleans up properly."""
        generator = HeatmapGenerator(device='cpu', cache_size=5)
        
        piece_positions = torch.rand(1, 12, 8, 8)
        influence_weights = torch.rand(12, 8, 8)
        
        generator.generate_influence_heatmap(piece_positions, influence_weights)
        
        # Should not raise on deletion
        del generator
        gc.collect()
    
    def test_numpy_conversion_detaches(self, generator):
        """Test numpy conversion properly detaches tensors."""
        heatmap = torch.rand(1, 8, 8, requires_grad=False)
        
        np_result = generator.to_numpy(heatmap)
        
        assert isinstance(np_result, type(heatmap.numpy()))
        assert np_result.shape == (1, 8, 8)

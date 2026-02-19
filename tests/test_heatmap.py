"""Tests for heatmap generation."""

import pytest
import numpy as np
import torch

from chess_vision.visualization.heatmap import HeatmapGenerator, MultiLayerHeatmap


class TestHeatmapGenerator:
    """Tests for HeatmapGenerator class."""
    
    def test_basic_generation(self):
        """Test basic heatmap generation."""
        generator = HeatmapGenerator()
        values = np.random.rand(8, 8)
        
        heatmap = generator.generate(values)
        
        assert heatmap.shape == (8, 8, 4)
        assert heatmap.dtype == np.float64 or heatmap.dtype == np.float32
        assert np.all(heatmap >= 0) and np.all(heatmap <= 1)
    
    def test_torch_tensor_input(self):
        """Test that torch tensors are handled correctly."""
        generator = HeatmapGenerator()
        values = torch.rand(8, 8)
        
        heatmap = generator.generate(values)
        
        assert heatmap.shape == (8, 8, 4)
    
    def test_constant_values_normalization(self):
        """Test that constant input values don't cause division by zero."""
        generator = HeatmapGenerator()
        
        # All zeros
        values = np.zeros((8, 8))
        heatmap = generator.generate(values)
        assert heatmap.shape == (8, 8, 4)
        assert not np.any(np.isnan(heatmap))
        assert not np.any(np.isinf(heatmap))
        
        # All same non-zero value
        values = np.full((8, 8), 5.0)
        heatmap = generator.generate(values)
        assert not np.any(np.isnan(heatmap))
        assert not np.any(np.isinf(heatmap))
    
    def test_invalid_shape_raises(self):
        """Test that invalid shapes raise ValueError."""
        generator = HeatmapGenerator()
        
        with pytest.raises(ValueError):
            generator.generate(np.random.rand(4, 4))
        
        with pytest.raises(ValueError):
            generator.generate(np.random.rand(8, 8, 3))
    
    def test_symmetric_normalization(self):
        """Test symmetric normalization around zero."""
        generator = HeatmapGenerator(normalize_method="symmetric")
        
        # Values centered at zero
        values = np.array([
            [-1, -0.5, 0, 0.5, 1, 0.5, 0, -0.5],
            [-0.5, 0, 0.5, 1, 0.5, 0, -0.5, -1],
            [0, 0.5, 1, 0.5, 0, -0.5, -1, -0.5],
            [0.5, 1, 0.5, 0, -0.5, -1, -0.5, 0],
            [1, 0.5, 0, -0.5, -1, -0.5, 0, 0.5],
            [0.5, 0, -0.5, -1, -0.5, 0, 0.5, 1],
            [0, -0.5, -1, -0.5, 0, 0.5, 1, 0.5],
            [-0.5, -1, -0.5, 0, 0.5, 1, 0.5, 0]
        ])
        
        heatmap = generator.generate(values)
        assert not np.any(np.isnan(heatmap))
    
    def test_move_probability_map_zero_probs(self):
        """Test move probability map with all zero probabilities."""
        generator = HeatmapGenerator()
        
        probs = np.zeros((8, 8))
        heatmap = generator.generate_move_probability_map(probs)
        
        assert heatmap.shape == (8, 8, 4)
        assert not np.any(np.isnan(heatmap))
    
    def test_move_probability_map_with_source(self):
        """Test move probability map highlights source square."""
        generator = HeatmapGenerator()
        
        probs = np.random.rand(8, 8)
        source = (3, 4)
        
        heatmap = generator.generate_move_probability_map(probs, source_square=source)
        
        # Source square should be blue
        assert np.allclose(heatmap[3, 4, :3], [0, 0, 1])
    
    def test_influence_map(self):
        """Test influence map generation."""
        generator = HeatmapGenerator()
        
        pieces = np.zeros((8, 8))
        pieces[0, 0] = 1
        
        attack = np.random.rand(8, 8)
        defense = np.random.rand(8, 8)
        
        heatmap = generator.generate_influence_map(pieces, attack, defense)
        
        assert heatmap.shape == (8, 8, 4)
        assert not np.any(np.isnan(heatmap))
    
    def test_clip_percentile(self):
        """Test outlier clipping with percentile."""
        generator = HeatmapGenerator()
        
        values = np.random.rand(8, 8)
        values[0, 0] = 100  # Outlier
        values[7, 7] = -100  # Outlier
        
        heatmap = generator.generate(values, clip_percentile=5)
        
        assert not np.any(np.isnan(heatmap))


class TestMultiLayerHeatmap:
    """Tests for MultiLayerHeatmap class."""
    
    def test_add_and_composite_layers(self):
        """Test adding and compositing multiple layers."""
        multi = MultiLayerHeatmap()
        
        layer1 = np.random.rand(8, 8, 4)
        layer2 = np.random.rand(8, 8, 4)
        
        multi.add_layer("attack", layer1, weight=1.0)
        multi.add_layer("defense", layer2, weight=0.5)
        
        result = multi.composite(method="weighted")
        
        assert result.shape == (8, 8, 4)
    
    def test_empty_composite(self):
        """Test compositing with no layers."""
        multi = MultiLayerHeatmap()
        
        result = multi.composite()
        
        assert result.shape == (8, 8, 4)
        assert np.allclose(result, 0)
    
    def test_max_composite(self):
        """Test max compositing method."""
        multi = MultiLayerHeatmap()
        
        layer1 = np.zeros((8, 8, 4))
        layer1[0, 0] = [1, 0, 0, 1]
        
        layer2 = np.zeros((8, 8, 4))
        layer2[0, 0] = [0, 1, 0, 1]
        
        multi.add_layer("l1", layer1)
        multi.add_layer("l2", layer2)
        
        result = multi.composite(method="max")
        
        assert result[0, 0, 0] == 1  # Max of red channel
        assert result[0, 0, 1] == 1  # Max of green channel
    
    def test_remove_layer(self):
        """Test removing a layer."""
        multi = MultiLayerHeatmap()
        
        layer1 = np.random.rand(8, 8, 4)
        multi.add_layer("test", layer1)
        
        assert "test" in multi.layers
        
        multi.remove_layer("test")
        
        assert "test" not in multi.layers
    
    def test_zero_weights_composite(self):
        """Test compositing with zero weights doesn't crash."""
        multi = MultiLayerHeatmap()
        
        layer1 = np.random.rand(8, 8, 4)
        multi.add_layer("test", layer1, weight=0.0)
        
        result = multi.composite(method="weighted")
        
        assert result.shape == (8, 8, 4)
        assert not np.any(np.isnan(result))

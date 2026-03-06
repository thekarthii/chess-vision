"""Heatmap generation for chess board visualization."""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple, Dict, List
import weakref


class HeatmapGenerator:
    """Generates various heatmaps for chess position analysis."""
    
    def __init__(self, device: str = 'cpu', cache_size: int = 100):
        self.device = device
        self.cache_size = cache_size
        self._cache: Dict[str, torch.Tensor] = {}
        self._cache_order: List[str] = []
        self._temp_tensors: List[weakref.ref] = []
    
    def _manage_cache(self, key: str, tensor: torch.Tensor) -> None:
        """Manage LRU cache for heatmaps with proper memory cleanup."""
        if key in self._cache:
            self._cache_order.remove(key)
            self._cache_order.append(key)
            return
        
        if len(self._cache) >= self.cache_size:
            oldest_key = self._cache_order.pop(0)
            old_tensor = self._cache.pop(oldest_key)
            del old_tensor
        
        self._cache[key] = tensor.detach().clone()
        self._cache_order.append(key)
    
    def _register_temp_tensor(self, tensor: torch.Tensor) -> torch.Tensor:
        """Register temporary tensor for cleanup tracking."""
        self._temp_tensors.append(weakref.ref(tensor))
        return tensor
    
    def cleanup_temp_tensors(self) -> int:
        """Clean up temporary tensors and return count of cleaned."""
        cleaned = 0
        alive_refs = []
        
        for ref in self._temp_tensors:
            tensor = ref()
            if tensor is not None:
                alive_refs.append(ref)
            else:
                cleaned += 1
        
        self._temp_tensors = alive_refs
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return cleaned
    
    def clear_cache(self) -> None:
        """Clear all cached heatmaps and free memory."""
        for key in list(self._cache.keys()):
            del self._cache[key]
        self._cache.clear()
        self._cache_order.clear()
        self.cleanup_temp_tensors()
    
    def generate_influence_heatmap(
        self,
        piece_positions: torch.Tensor,
        influence_weights: torch.Tensor
    ) -> torch.Tensor:
        """Generate piece influence zone heatmap.
        
        Args:
            piece_positions: Tensor of shape (batch, 12, 8, 8) for piece locations
            influence_weights: Tensor of shape (12, 8, 8) for influence patterns
            
        Returns:
            Heatmap tensor of shape (batch, 8, 8)
        """
        cache_key = f"influence_{piece_positions.sum().item():.4f}"
        if cache_key in self._cache:
            return self._cache[cache_key].clone()
        
        with torch.no_grad():
            batch_size = piece_positions.shape[0]
            heatmap = torch.zeros(batch_size, 8, 8, device=self.device)
            
            for piece_idx in range(12):
                piece_layer = piece_positions[:, piece_idx]
                weight_layer = influence_weights[piece_idx]
                
                # Apply convolution for influence spread
                influence = F.conv2d(
                    piece_layer.unsqueeze(1),
                    weight_layer.unsqueeze(0).unsqueeze(0),
                    padding=3
                )[:, 0, :8, :8]
                
                heatmap = heatmap + influence
                del influence
            
            # Normalize to [0, 1]
            heatmap = self._normalize_heatmap(heatmap)
            self._manage_cache(cache_key, heatmap)
        
        return heatmap
    
    def generate_attack_vector_heatmap(
        self,
        attack_tensors: torch.Tensor,
        defense_tensors: torch.Tensor
    ) -> torch.Tensor:
        """Generate attack vector visualization.
        
        Args:
            attack_tensors: Tensor of shape (batch, 8, 8) for attack squares
            defense_tensors: Tensor of shape (batch, 8, 8) for defense squares
            
        Returns:
            Combined heatmap showing attack/defense balance
        """
        with torch.no_grad():
            # Positive values = attacking advantage, negative = defensive
            balance = attack_tensors - defense_tensors
            
            # Separate positive and negative for visualization
            attack_heat = F.relu(balance)
            defense_heat = F.relu(-balance)
            
            # Combine into single heatmap with range [-1, 1]
            combined = attack_heat - defense_heat
            max_val = combined.abs().max()
            
            if max_val > 0:
                combined = combined / max_val
            
            # Clean up intermediate tensors
            del balance, attack_heat, defense_heat
        
        return combined
    
    def generate_positional_strength_heatmap(
        self,
        model_activations: torch.Tensor,
        layer_weights: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """Generate positional strength heatmap from model activations.
        
        Args:
            model_activations: Tensor of shape (batch, channels, 8, 8)
            layer_weights: Optional weights for channel importance
            
        Returns:
            Positional strength heatmap of shape (batch, 8, 8)
        """
        with torch.no_grad():
            if layer_weights is None:
                layer_weights = torch.ones(
                    model_activations.shape[1],
                    device=self.device
                )
            
            # Weighted sum across channels
            weighted = model_activations * layer_weights.view(1, -1, 1, 1)
            heatmap = weighted.sum(dim=1)
            
            heatmap = self._normalize_heatmap(heatmap)
            
            del weighted
        
        return heatmap
    
    def _normalize_heatmap(self, heatmap: torch.Tensor) -> torch.Tensor:
        """Normalize heatmap to [0, 1] range per batch."""
        batch_size = heatmap.shape[0]
        
        for b in range(batch_size):
            min_val = heatmap[b].min()
            max_val = heatmap[b].max()
            
            if max_val - min_val > 1e-8:
                heatmap[b] = (heatmap[b] - min_val) / (max_val - min_val)
            else:
                heatmap[b] = torch.zeros_like(heatmap[b])
        
        return heatmap
    
    def generate_composite_heatmap(
        self,
        influence: torch.Tensor,
        attack: torch.Tensor,
        positional: torch.Tensor,
        weights: Tuple[float, float, float] = (0.4, 0.35, 0.25)
    ) -> torch.Tensor:
        """Combine multiple heatmaps into composite visualization.
        
        Args:
            influence: Influence zone heatmap
            attack: Attack vector heatmap
            positional: Positional strength heatmap
            weights: Weights for each component
            
        Returns:
            Composite heatmap
        """
        with torch.no_grad():
            # Normalize attack heatmap from [-1, 1] to [0, 1]
            attack_normalized = (attack + 1) / 2
            
            composite = (
                weights[0] * influence +
                weights[1] * attack_normalized +
                weights[2] * positional
            )
            
            composite = self._normalize_heatmap(composite)
            
            del attack_normalized
        
        return composite
    
    def to_numpy(self, heatmap: torch.Tensor) -> np.ndarray:
        """Convert heatmap tensor to numpy array with proper cleanup."""
        with torch.no_grad():
            result = heatmap.detach().cpu().numpy()
        return result
    
    def __del__(self):
        """Cleanup on deletion."""
        self.clear_cache()

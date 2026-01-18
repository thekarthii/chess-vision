"""Neural network models for chess move prediction and evaluation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
import numpy as np


class ResidualBlock(nn.Module):
    """Residual block with skip connection for deep network training."""
    
    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        return F.relu(out)


class AttentionModule(nn.Module):
    """Self-attention module for capturing long-range piece interactions."""
    
    def __init__(self, channels: int, num_heads: int = 8):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = channels // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)
        self.attention_weights = None  # Store for visualization
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        qkv = self.qkv(x).reshape(B, 3, self.num_heads, self.head_dim, H * W)
        q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
        
        # Compute attention scores
        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = F.softmax(attn, dim=-1)
        self.attention_weights = attn.detach()  # Store for visualization
        
        # Apply attention to values
        out = (v @ attn.transpose(-2, -1)).reshape(B, C, H, W)
        return self.proj(out)
    
    def get_attention_map(self) -> Optional[np.ndarray]:
        """Return attention weights as numpy array for visualization."""
        if self.attention_weights is not None:
            return self.attention_weights.cpu().numpy()
        return None


class ChessNet(nn.Module):
    """Main convolutional neural network for chess position analysis.
    
    Architecture:
    - Input: 12 planes (6 piece types x 2 colors) + auxiliary features
    - Residual tower with attention modules
    - Dual output heads: policy (move probabilities) and value (position evaluation)
    """
    
    INPUT_CHANNELS = 18  # 12 piece planes + 6 auxiliary (castling, en passant, turn, etc.)
    
    def __init__(
        self,
        num_filters: int = 256,
        num_residual_blocks: int = 19,
        num_attention_blocks: int = 2
    ):
        super().__init__()
        
        # Initial convolution
        self.input_conv = nn.Sequential(
            nn.Conv2d(self.INPUT_CHANNELS, num_filters, kernel_size=3, padding=1),
            nn.BatchNorm2d(num_filters),
            nn.ReLU()
        )
        
        # Residual tower with interspersed attention
        self.residual_blocks = nn.ModuleList()
        self.attention_blocks = nn.ModuleDict()
        
        attention_positions = np.linspace(0, num_residual_blocks - 1, num_attention_blocks + 2)[1:-1]
        attention_positions = set(int(p) for p in attention_positions)
        
        for i in range(num_residual_blocks):
            self.residual_blocks.append(ResidualBlock(num_filters))
            if i in attention_positions:
                self.attention_blocks[str(i)] = AttentionModule(num_filters)
        
        # Policy head: predicts move probabilities (73 possible move types x 64 squares)
        self.policy_head = nn.Sequential(
            nn.Conv2d(num_filters, 32, kernel_size=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 64, 4672)  # All possible chess moves encoded
        )
        
        # Value head: evaluates position strength
        self.value_head = nn.Sequential(
            nn.Conv2d(num_filters, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Tanh()  # Output in range [-1, 1]
        )
        
        self._feature_maps = {}  # Store intermediate activations
    
    def forward(
        self,
        x: torch.Tensor,
        return_features: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, torch.Tensor]]]:
        """Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch, 18, 8, 8)
            return_features: Whether to return intermediate feature maps
            
        Returns:
            policy: Move probability logits (batch, 4672)
            value: Position evaluation (batch, 1)
            features: Optional dict of intermediate activations
        """
        self._feature_maps.clear()
        
        out = self.input_conv(x)
        if return_features:
            self._feature_maps['input_conv'] = out.detach()
        
        for i, block in enumerate(self.residual_blocks):
            out = block(out)
            if return_features:
                self._feature_maps[f'residual_{i}'] = out.detach()
            
            if str(i) in self.attention_blocks:
                out = out + self.attention_blocks[str(i)](out)
                if return_features:
                    self._feature_maps[f'attention_{i}'] = out.detach()
        
        policy = self.policy_head(out)
        value = self.value_head(out)
        
        features = self._feature_maps if return_features else None
        return policy, value, features
    
    def get_attention_maps(self) -> Dict[str, np.ndarray]:
        """Retrieve attention weights from all attention modules."""
        maps = {}
        for name, module in self.attention_blocks.items():
            attn = module.get_attention_map()
            if attn is not None:
                maps[f'attention_{name}'] = attn
        return maps


class MultiHeadEvaluator(nn.Module):
    """Multi-head evaluation system for specialized analysis.
    
    Analyzes tactical threats, positional advantages, and endgame patterns
    simultaneously through specialized evaluation heads.
    """
    
    def __init__(self, feature_channels: int = 256):
        super().__init__()
        
        # Tactical head: short-term threats, captures, checks
        self.tactical_head = nn.Sequential(
            nn.Conv2d(feature_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 8)  # 8 tactical threat categories
        )
        
        # Positional head: pawn structure, piece activity, king safety
        self.positional_head = nn.Sequential(
            nn.Conv2d(feature_channels, 64, kernel_size=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 64, 128),
            nn.ReLU(),
            nn.Linear(128, 6)  # 6 positional factors
        )
        
        # Endgame head: specialized endgame pattern recognition
        self.endgame_head = nn.Sequential(
            nn.Conv2d(feature_channels, 32, kernel_size=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 4)  # Endgame classification scores
        )
    
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Analyze position through all specialized heads.
        
        Args:
            features: Feature tensor from main network (batch, channels, 8, 8)
            
        Returns:
            Dictionary with tactical, positional, and endgame evaluations
        """
        return {
            'tactical': torch.sigmoid(self.tactical_head(features)),
            'positional': torch.tanh(self.positional_head(features)),
            'endgame': torch.softmax(self.endgame_head(features), dim=-1)
        }

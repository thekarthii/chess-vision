"""Multi-head evaluation system for chess position analysis."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class TacticalHead(nn.Module):
    """Evaluation head for tactical threats and combinations."""
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        
        # Output layers for different tactical elements
        self.fork_detector = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.pin_detector = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.skewer_detector = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.discovered_attack = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        
        # Global tactical score
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.tactical_score = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for tactical evaluation.
        
        Args:
            x: Feature tensor of shape (batch, channels, 8, 8)
            
        Returns:
            Dictionary containing tactical evaluation outputs
        """
        # Ensure input has correct spatial dimensions
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, self.input_dim, 8, 8)
        elif x.dim() == 3:
            # Handle case where batch dim might be missing
            x = x.unsqueeze(0)
        
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        
        # Tactical pattern detection maps
        forks = torch.sigmoid(self.fork_detector(h))
        pins = torch.sigmoid(self.pin_detector(h))
        skewers = torch.sigmoid(self.skewer_detector(h))
        discovered = torch.sigmoid(self.discovered_attack(h))
        
        # Global tactical assessment
        pooled = self.global_pool(h).flatten(1)
        score = torch.tanh(self.tactical_score(pooled))
        
        return {
            'fork_map': forks,
            'pin_map': pins,
            'skewer_map': skewers,
            'discovered_attack_map': discovered,
            'tactical_score': score
        }


class PositionalHead(nn.Module):
    """Evaluation head for positional advantages."""
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        
        # Positional factors
        self.king_safety = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.pawn_structure = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.piece_activity = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.space_control = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        
        # Global positional score
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.positional_score = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for positional evaluation.
        
        Args:
            x: Feature tensor of shape (batch, channels, 8, 8)
            
        Returns:
            Dictionary containing positional evaluation outputs
        """
        # Ensure input has correct spatial dimensions
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, self.input_dim, 8, 8)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        
        h = F.relu(self.bn1(self.conv1(x)))
        h = F.relu(self.bn2(self.conv2(h)))
        
        # Positional factor maps
        king_safety_map = torch.sigmoid(self.king_safety(h))
        pawn_structure_map = torch.sigmoid(self.pawn_structure(h))
        activity_map = torch.sigmoid(self.piece_activity(h))
        space_map = torch.sigmoid(self.space_control(h))
        
        # Global positional assessment
        pooled = self.global_pool(h).flatten(1)
        score = torch.tanh(self.positional_score(pooled))
        
        return {
            'king_safety_map': king_safety_map,
            'pawn_structure_map': pawn_structure_map,
            'piece_activity_map': activity_map,
            'space_control_map': space_map,
            'positional_score': score
        }


class EndgameHead(nn.Module):
    """Evaluation head for endgame patterns."""
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 64):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        self.conv1 = nn.Conv2d(input_dim, hidden_dim, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(hidden_dim)
        
        # Endgame specific patterns
        self.king_centralization = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.passed_pawns = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        self.piece_coordination = nn.Conv2d(hidden_dim, 1, kernel_size=1)
        
        # Endgame phase detection and score
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.phase_detector = nn.Linear(hidden_dim, 3)  # opening, middlegame, endgame
        self.endgame_score = nn.Linear(hidden_dim, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for endgame evaluation.
        
        Args:
            x: Feature tensor of shape (batch, channels, 8, 8)
            
        Returns:
            Dictionary containing endgame evaluation outputs
        """
        # Ensure input has correct spatial dimensions
        if x.dim() == 2:
            batch_size = x.size(0)
            x = x.view(batch_size, self.input_dim, 8, 8)
        elif x.dim() == 3:
            x = x.unsqueeze(0)
        
        h = F.relu(self.bn1(self.conv1(x)))
        
        # Endgame pattern maps
        king_central = torch.sigmoid(self.king_centralization(h))
        passed = torch.sigmoid(self.passed_pawns(h))
        coordination = torch.sigmoid(self.piece_coordination(h))
        
        # Game phase and endgame score
        pooled = self.global_pool(h).flatten(1)
        phase = F.softmax(self.phase_detector(pooled), dim=-1)
        score = torch.tanh(self.endgame_score(pooled))
        
        return {
            'king_centralization_map': king_central,
            'passed_pawn_map': passed,
            'coordination_map': coordination,
            'game_phase': phase,
            'endgame_score': score
        }


class MultiHeadEvaluation(nn.Module):
    """Combined multi-head evaluation system."""
    
    def __init__(self, input_dim: int = 256, hidden_dim: int = 128):
        super().__init__()
        self.input_dim = input_dim
        
        self.tactical_head = TacticalHead(input_dim, hidden_dim)
        self.positional_head = PositionalHead(input_dim, hidden_dim)
        self.endgame_head = EndgameHead(input_dim, hidden_dim // 2)
        
        # Final aggregation
        self.aggregator = nn.Linear(3, 1)
        
    def forward(
        self, 
        x: torch.Tensor,
        return_all: bool = True
    ) -> Dict[str, torch.Tensor]:
        """Forward pass through all evaluation heads.
        
        Args:
            x: Feature tensor of shape (batch, channels, 8, 8)
            return_all: Whether to return all intermediate outputs
            
        Returns:
            Dictionary containing evaluation outputs from all heads
        """
        # Run all heads
        tactical = self.tactical_head(x)
        positional = self.positional_head(x)
        endgame = self.endgame_head(x)
        
        # Aggregate scores
        scores = torch.cat([
            tactical['tactical_score'],
            positional['positional_score'],
            endgame['endgame_score']
        ], dim=-1)
        
        final_score = torch.tanh(self.aggregator(scores))
        
        result = {
            'final_score': final_score,
            'tactical_score': tactical['tactical_score'],
            'positional_score': positional['positional_score'],
            'endgame_score': endgame['endgame_score'],
            'game_phase': endgame['game_phase']
        }
        
        if return_all:
            result['tactical'] = tactical
            result['positional'] = positional
            result['endgame'] = endgame
            
        return result

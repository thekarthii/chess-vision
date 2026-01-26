"""Specialized evaluation heads for different aspects of chess analysis."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Tuple, Optional


class BaseEvaluationHead(nn.Module):
    """Base class for evaluation heads."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        raise NotImplementedError


class TacticalHead(BaseEvaluationHead):
    """Evaluates tactical threats, captures, and forcing moves."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__(input_dim, hidden_dim)
        
        self.threat_detector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        
        # Detect hanging pieces (64 squares)
        self.hanging_pieces = nn.Linear(hidden_dim // 2, 64)
        
        # Detect attack threats (64 squares)
        self.attack_threats = nn.Linear(hidden_dim // 2, 64)
        
        # Detect fork/pin/skewer patterns
        self.tactical_patterns = nn.Linear(hidden_dim // 2, 5)  # fork, pin, skewer, discovery, deflection
        
        # Overall tactical score
        self.tactical_score = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate tactical elements of the position.
        
        Args:
            x: Feature tensor from main network [batch, input_dim]
            
        Returns:
            Dictionary containing tactical evaluations
        """
        features = self.threat_detector(x)
        
        hanging = torch.sigmoid(self.hanging_pieces(features))
        attacks = torch.sigmoid(self.attack_threats(features))
        patterns = torch.softmax(self.tactical_patterns(features), dim=-1)
        score = torch.tanh(self.tactical_score(features))
        
        return {
            "hanging_pieces": hanging.view(-1, 8, 8),
            "attack_threats": attacks.view(-1, 8, 8),
            "tactical_patterns": patterns,
            "tactical_score": score.squeeze(-1),
        }


class PositionalHead(BaseEvaluationHead):
    """Evaluates positional factors like piece activity and pawn structure."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__(input_dim, hidden_dim)
        
        self.positional_analyzer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        
        # Piece activity scores per square
        self.piece_activity = nn.Linear(hidden_dim // 2, 64)
        
        # Pawn structure evaluation
        self.pawn_structure = nn.Linear(hidden_dim // 2, 8)  # doubled, isolated, passed, etc.
        
        # King safety
        self.king_safety = nn.Linear(hidden_dim // 2, 2)  # white, black
        
        # Space control
        self.space_control = nn.Linear(hidden_dim // 2, 64)
        
        # Overall positional score
        self.positional_score = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate positional elements of the position.
        
        Args:
            x: Feature tensor from main network [batch, input_dim]
            
        Returns:
            Dictionary containing positional evaluations
        """
        features = self.positional_analyzer(x)
        
        activity = torch.sigmoid(self.piece_activity(features))
        pawns = torch.sigmoid(self.pawn_structure(features))
        king = torch.sigmoid(self.king_safety(features))
        space = torch.sigmoid(self.space_control(features))
        score = torch.tanh(self.positional_score(features))
        
        return {
            "piece_activity": activity.view(-1, 8, 8),
            "pawn_structure": pawns,
            "king_safety": king,
            "space_control": space.view(-1, 8, 8),
            "positional_score": score.squeeze(-1),
        }


class EndgameHead(BaseEvaluationHead):
    """Specialized evaluation for endgame positions."""
    
    def __init__(self, input_dim: int, hidden_dim: int = 256):
        super().__init__(input_dim, hidden_dim)
        
        self.endgame_analyzer = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
        )
        
        # Endgame phase detection (0 = opening, 1 = endgame)
        self.phase_detector = nn.Linear(hidden_dim // 2, 1)
        
        # King centralization importance
        self.king_centralization = nn.Linear(hidden_dim // 2, 64)
        
        # Pawn promotion potential per file
        self.promotion_potential = nn.Linear(hidden_dim // 2, 8)
        
        # Drawn position likelihood
        self.draw_probability = nn.Linear(hidden_dim // 2, 1)
        
        # Conversion difficulty (how hard to convert advantage)
        self.conversion_difficulty = nn.Linear(hidden_dim // 2, 1)
        
        # Overall endgame score
        self.endgame_score = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Evaluate endgame-specific elements.
        
        Args:
            x: Feature tensor from main network [batch, input_dim]
            
        Returns:
            Dictionary containing endgame evaluations
        """
        features = self.endgame_analyzer(x)
        
        phase = torch.sigmoid(self.phase_detector(features))
        king_central = torch.sigmoid(self.king_centralization(features))
        promotion = torch.sigmoid(self.promotion_potential(features))
        draw_prob = torch.sigmoid(self.draw_probability(features))
        conversion = torch.sigmoid(self.conversion_difficulty(features))
        score = torch.tanh(self.endgame_score(features))
        
        return {
            "game_phase": phase.squeeze(-1),
            "king_centralization": king_central.view(-1, 8, 8),
            "promotion_potential": promotion,
            "draw_probability": draw_prob.squeeze(-1),
            "conversion_difficulty": conversion.squeeze(-1),
            "endgame_score": score.squeeze(-1),
        }

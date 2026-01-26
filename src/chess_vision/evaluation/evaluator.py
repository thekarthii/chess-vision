"""Multi-head evaluator combining all evaluation aspects."""

import torch
import torch.nn as nn
from typing import Dict, Optional, List
from .heads import TacticalHead, PositionalHead, EndgameHead


class MultiHeadEvaluator(nn.Module):
    """Combines multiple evaluation heads for comprehensive position analysis."""
    
    def __init__(
        self,
        input_dim: int = 512,
        hidden_dim: int = 256,
        use_tactical: bool = True,
        use_positional: bool = True,
        use_endgame: bool = True,
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        
        # Initialize evaluation heads
        self.heads = nn.ModuleDict()
        self.head_weights = nn.ParameterDict()
        
        if use_tactical:
            self.heads["tactical"] = TacticalHead(input_dim, hidden_dim)
            self.head_weights["tactical"] = nn.Parameter(torch.tensor(1.0))
            
        if use_positional:
            self.heads["positional"] = PositionalHead(input_dim, hidden_dim)
            self.head_weights["positional"] = nn.Parameter(torch.tensor(1.0))
            
        if use_endgame:
            self.heads["endgame"] = EndgameHead(input_dim, hidden_dim)
            self.head_weights["endgame"] = nn.Parameter(torch.tensor(1.0))
        
        # Final aggregation layer
        num_heads = len(self.heads)
        self.score_aggregator = nn.Sequential(
            nn.Linear(num_heads, num_heads * 2),
            nn.ReLU(),
            nn.Linear(num_heads * 2, 1),
            nn.Tanh(),
        )
        
    def forward(
        self,
        x: torch.Tensor,
        return_all_heads: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run all evaluation heads and aggregate results.
        
        Args:
            x: Feature tensor from main network [batch, input_dim]
            return_all_heads: Whether to return individual head outputs
            
        Returns:
            Dictionary containing evaluations from all heads and aggregate score
        """
        results = {}
        head_scores = []
        
        for name, head in self.heads.items():
            head_output = head(x)
            
            if return_all_heads:
                results[name] = head_output
            
            # Extract the main score from each head
            score_key = f"{name}_score"
            if score_key in head_output:
                weighted_score = head_output[score_key] * self.head_weights[name]
                head_scores.append(weighted_score)
        
        # Aggregate scores
        if head_scores:
            stacked_scores = torch.stack(head_scores, dim=-1)
            aggregate_score = self.score_aggregator(stacked_scores).squeeze(-1)
            results["aggregate_score"] = aggregate_score
            results["head_scores"] = stacked_scores
        
        return results
    
    def get_evaluation_summary(self, x: torch.Tensor) -> Dict[str, float]:
        """Get a simplified evaluation summary for a single position.
        
        Args:
            x: Feature tensor [1, input_dim]
            
        Returns:
            Dictionary with scalar evaluation values
        """
        with torch.no_grad():
            results = self.forward(x, return_all_heads=True)
        
        summary = {}
        
        # Extract key metrics
        if "tactical" in results:
            tactical = results["tactical"]
            summary["tactical_score"] = tactical["tactical_score"].item()
            summary["max_threat"] = tactical["attack_threats"].max().item()
            
        if "positional" in results:
            positional = results["positional"]
            summary["positional_score"] = positional["positional_score"].item()
            summary["king_safety_white"] = positional["king_safety"][0, 0].item()
            summary["king_safety_black"] = positional["king_safety"][0, 1].item()
            
        if "endgame" in results:
            endgame = results["endgame"]
            summary["game_phase"] = endgame["game_phase"].item()
            summary["draw_probability"] = endgame["draw_probability"].item()
            summary["endgame_score"] = endgame["endgame_score"].item()
            
        summary["aggregate_score"] = results["aggregate_score"].item()
        
        return summary
    
    def get_active_heads(self) -> List[str]:
        """Return list of active evaluation heads."""
        return list(self.heads.keys())
    
    def set_head_weight(self, head_name: str, weight: float) -> None:
        """Adjust the weight of a specific evaluation head.
        
        Args:
            head_name: Name of the head ('tactical', 'positional', 'endgame')
            weight: New weight value
        """
        if head_name in self.head_weights:
            self.head_weights[head_name].data.fill_(weight)
        else:
            raise ValueError(f"Unknown head: {head_name}")

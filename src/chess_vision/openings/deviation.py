"""Deviation analysis for comparing games to theoretical opening lines."""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from .book import OpeningBook, OpeningLine


class DeviationType(Enum):
    """Types of deviations from opening theory."""
    NOVELTY = "novelty"  # New move not in book
    SIDELINE = "sideline"  # Known but less common move
    INACCURACY = "inaccuracy"  # Suboptimal deviation
    BLUNDER = "blunder"  # Significant deviation leading to disadvantage
    IMPROVEMENT = "improvement"  # Better than theoretical main line


@dataclass
class Deviation:
    """Represents a deviation from opening theory."""
    move_number: int
    played_move: str
    book_moves: List[str]
    deviation_type: DeviationType
    opening_name: str
    eco_code: str
    evaluation_before: Optional[float] = None
    evaluation_after: Optional[float] = None
    comment: str = ""
    
    @property
    def eval_change(self) -> Optional[float]:
        """Calculate evaluation change from the deviation."""
        if self.evaluation_before is not None and self.evaluation_after is not None:
            return self.evaluation_after - self.evaluation_before
        return None
    
    def to_dict(self) -> Dict:
        """Convert deviation to dictionary."""
        return {
            'move_number': self.move_number,
            'played_move': self.played_move,
            'book_moves': self.book_moves,
            'deviation_type': self.deviation_type.value,
            'opening_name': self.opening_name,
            'eco_code': self.eco_code,
            'evaluation_before': self.evaluation_before,
            'evaluation_after': self.evaluation_after,
            'eval_change': self.eval_change,
            'comment': self.comment
        }


@dataclass
class DeviationAnalysis:
    """Complete analysis of deviations in a game."""
    opening_reached: Optional[OpeningLine]
    deviation_point: Optional[int]  # Move number where deviation occurred
    deviations: List[Deviation]
    book_depth: int  # How many moves stayed in book
    total_moves: int
    
    @property
    def book_percentage(self) -> float:
        """Percentage of game that followed book."""
        if self.total_moves == 0:
            return 0.0
        return (self.book_depth / self.total_moves) * 100
    
    @property
    def first_deviation(self) -> Optional[Deviation]:
        """Get the first deviation from book."""
        return self.deviations[0] if self.deviations else None
    
    def summary(self) -> str:
        """Generate human-readable summary."""
        lines = []
        
        if self.opening_reached:
            lines.append(f"Opening: {self.opening_reached.name} ({self.opening_reached.eco_code})")
        else:
            lines.append("Opening: Unknown/Non-standard")
        
        lines.append(f"Book depth: {self.book_depth} moves ({self.book_percentage:.1f}%)")
        
        if self.deviations:
            lines.append(f"Deviations: {len(self.deviations)}")
            first = self.first_deviation
            if first:
                lines.append(f"First deviation: Move {first.move_number} ({first.played_move})")
                lines.append(f"  Type: {first.deviation_type.value}")
                if first.book_moves:
                    lines.append(f"  Book moves: {', '.join(first.book_moves)}")
        else:
            lines.append("No deviations - followed book entirely")
        
        return "\n".join(lines)


class DeviationAnalyzer:
    """Analyzes games for deviations from opening theory."""
    
    def __init__(self, opening_book: Optional[OpeningBook] = None):
        self.book = opening_book or OpeningBook()
        self.eval_threshold_inaccuracy = 0.3  # Centipawns
        self.eval_threshold_blunder = 1.0
    
    def analyze_game(self, moves: List[str], 
                     evaluations: Optional[List[float]] = None) -> DeviationAnalysis:
        """Analyze a complete game for opening deviations."""
        deviations = []
        book_depth = 0
        opening_reached = None
        deviation_point = None
        
        move_history = []
        in_book = True
        
        for i, move in enumerate(moves):
            move_number = (i // 2) + 1
            
            if in_book:
                # Check if still in book
                book_moves = self.book.get_book_moves(move_history)
                book_move_list = [m[0] for m in book_moves]
                
                if book_move_list:
                    if move in book_move_list:
                        book_depth = i + 1
                        current_opening = self.book.lookup(move_history + [move])
                        if current_opening:
                            opening_reached = current_opening
                    else:
                        # Deviation detected
                        in_book = False
                        deviation_point = move_number
                        
                        # Determine deviation type
                        eval_before = evaluations[i-1] if evaluations and i > 0 else None
                        eval_after = evaluations[i] if evaluations else None
                        
                        deviation_type = self._classify_deviation(
                            move, book_move_list, eval_before, eval_after
                        )
                        
                        current_opening = opening_reached or self.book.lookup(move_history)
                        
                        deviation = Deviation(
                            move_number=move_number,
                            played_move=move,
                            book_moves=book_move_list,
                            deviation_type=deviation_type,
                            opening_name=current_opening.name if current_opening else "Unknown",
                            eco_code=current_opening.eco_code if current_opening else "N/A",
                            evaluation_before=eval_before,
                            evaluation_after=eval_after,
                            comment=self._generate_comment(deviation_type, move, book_move_list)
                        )
                        deviations.append(deviation)
                else:
                    # No more book moves, we've left theory
                    in_book = False
                    if deviation_point is None:
                        deviation_point = move_number
            
            move_history.append(move)
        
        return DeviationAnalysis(
            opening_reached=opening_reached,
            deviation_point=deviation_point,
            deviations=deviations,
            book_depth=book_depth,
            total_moves=len(moves)
        )
    
    def _classify_deviation(
        self, 
        played_move: str, 
        book_moves: List[str],
        eval_before: Optional[float],
        eval_after: Optional[float]
    ) -> DeviationType:
        """Classify the type of deviation based on available information."""
        
        # If we have evaluations, use them
        if eval_before is not None and eval_after is not None:
            eval_change = eval_after - eval_before
            
            if eval_change > self.eval_threshold_inaccuracy:
                return DeviationType.IMPROVEMENT
            elif eval_change < -self.eval_threshold_blunder:
                return DeviationType.BLUNDER
            elif eval_change < -self.eval_threshold_inaccuracy:
                return DeviationType.INACCURACY
        
        # Without evaluations, classify as novelty or sideline
        # This is a simplification - in practice, we'd check a larger database
        return DeviationType.NOVELTY
    
    def _generate_comment(
        self, 
        deviation_type: DeviationType, 
        played_move: str,
        book_moves: List[str]
    ) -> str:
        """Generate a human-readable comment about the deviation."""
        if deviation_type == DeviationType.NOVELTY:
            return f"{played_move} is a novelty. Theory continues with {book_moves[0] if book_moves else 'various moves'}."
        elif deviation_type == DeviationType.SIDELINE:
            return f"{played_move} is a sideline. Main line is {book_moves[0] if book_moves else 'unknown'}."
        elif deviation_type == DeviationType.INACCURACY:
            return f"{played_move} is slightly inaccurate. Better was {book_moves[0] if book_moves else 'unknown'}."
        elif deviation_type == DeviationType.BLUNDER:
            return f"{played_move} is a significant mistake. Correct was {book_moves[0] if book_moves else 'unknown'}."
        elif deviation_type == DeviationType.IMPROVEMENT:
            return f"{played_move} may be an improvement over book moves."
        return ""
    
    def compare_to_master_game(
        self, 
        player_moves: List[str], 
        master_moves: List[str]
    ) -> List[Tuple[int, str, str]]:
        """Compare a player's game to a master game move by move."""
        differences = []
        
        for i, (player_move, master_move) in enumerate(zip(player_moves, master_moves)):
            if player_move != master_move:
                move_number = (i // 2) + 1
                differences.append((move_number, player_move, master_move))
        
        return differences
    
    def get_critical_deviations(
        self, 
        analysis: DeviationAnalysis,
        eval_threshold: float = 0.5
    ) -> List[Deviation]:
        """Get deviations that significantly affected the game."""
        critical = []
        
        for deviation in analysis.deviations:
            eval_change = deviation.eval_change
            if eval_change is not None and abs(eval_change) >= eval_threshold:
                critical.append(deviation)
            elif deviation.deviation_type in [DeviationType.BLUNDER, DeviationType.IMPROVEMENT]:
                critical.append(deviation)
        
        return critical

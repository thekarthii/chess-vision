"""Opening deviation analysis for comparing games against theoretical lines."""

import threading
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
from functools import lru_cache
import hashlib


@dataclass
class DeviationPoint:
    """Represents a point where a game deviates from theory."""
    move_number: int
    played_move: str
    theoretical_moves: List[str]
    opening_name: str
    deviation_quality: str  # 'novelty', 'inaccuracy', 'mistake', 'blunder'
    evaluation_delta: float
    

@dataclass 
class DeviationAnalysis:
    """Complete deviation analysis for a game."""
    game_moves: List[str]
    opening_name: str
    opening_eco: str
    deviation_point: Optional[DeviationPoint]
    theoretical_depth: int
    novelty_assessment: str
    similar_games: List[str]


class DeviationAnalyzer:
    """Analyzes games for deviations from opening theory."""
    
    def __init__(self, opening_book):
        self.opening_book = opening_book
        self._cache: Dict[str, DeviationAnalysis] = {}
        self._cache_lock = threading.RLock()
        self._pending_analyses: Dict[str, threading.Event] = {}
        self._pending_lock = threading.Lock()
        
    def _compute_cache_key(self, moves: List[str]) -> str:
        """Compute a stable cache key for a move sequence."""
        move_string = '|'.join(moves)
        return hashlib.sha256(move_string.encode()).hexdigest()[:16]
    
    def analyze_game(self, moves: List[str]) -> DeviationAnalysis:
        """Analyze a game for deviations from opening theory.
        
        Thread-safe implementation that prevents duplicate computation
        when multiple threads request the same analysis.
        """
        cache_key = self._compute_cache_key(moves)
        
        # Fast path: check cache without blocking
        with self._cache_lock:
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # Check if another thread is already computing this
        with self._pending_lock:
            if cache_key in self._pending_analyses:
                # Wait for the other thread to finish
                event = self._pending_analyses[cache_key]
            else:
                # Mark this key as being computed
                event = threading.Event()
                self._pending_analyses[cache_key] = event
                event = None  # Signal that we should compute
        
        if event is not None:
            # Another thread is computing, wait for it
            event.wait(timeout=30.0)
            with self._cache_lock:
                if cache_key in self._cache:
                    return self._cache[cache_key]
            # If still not in cache, compute ourselves
        
        try:
            # Perform the actual analysis
            result = self._perform_analysis(moves)
            
            with self._cache_lock:
                self._cache[cache_key] = result
            
            return result
        finally:
            # Signal any waiting threads
            with self._pending_lock:
                if cache_key in self._pending_analyses:
                    self._pending_analyses[cache_key].set()
                    del self._pending_analyses[cache_key]
    
    def _perform_analysis(self, moves: List[str]) -> DeviationAnalysis:
        """Perform the actual deviation analysis."""
        # Find where the game leaves known theory
        deviation_point = None
        theoretical_depth = 0
        opening_name = "Unknown"
        opening_eco = "A00"
        
        current_position = []
        for i, move in enumerate(moves):
            current_position.append(move)
            lookup = self.opening_book.lookup(current_position)
            
            if lookup is not None:
                theoretical_depth = i + 1
                opening_name = lookup.get('name', opening_name)
                opening_eco = lookup.get('eco', opening_eco)
            else:
                # This is where we deviate
                if i > 0:
                    prev_lookup = self.opening_book.lookup(current_position[:-1])
                    if prev_lookup and 'continuations' in prev_lookup:
                        theoretical_moves = list(prev_lookup['continuations'].keys())
                        deviation_point = DeviationPoint(
                            move_number=(i // 2) + 1,
                            played_move=move,
                            theoretical_moves=theoretical_moves[:5],
                            opening_name=opening_name,
                            deviation_quality=self._assess_deviation_quality(
                                move, theoretical_moves
                            ),
                            evaluation_delta=0.0
                        )
                break
        
        novelty_assessment = self._assess_novelty(
            deviation_point, theoretical_depth, len(moves)
        )
        
        similar_games = self._find_similar_games(moves[:theoretical_depth + 3])
        
        return DeviationAnalysis(
            game_moves=moves,
            opening_name=opening_name,
            opening_eco=opening_eco,
            deviation_point=deviation_point,
            theoretical_depth=theoretical_depth,
            novelty_assessment=novelty_assessment,
            similar_games=similar_games
        )
    
    def _assess_deviation_quality(
        self, played_move: str, theoretical_moves: List[str]
    ) -> str:
        """Assess the quality of a deviation from theory."""
        if not theoretical_moves:
            return 'novelty'
        
        # Simple heuristic based on move similarity
        played_dest = played_move[-2:] if len(played_move) >= 2 else ''
        
        for theo_move in theoretical_moves:
            theo_dest = theo_move[-2:] if len(theo_move) >= 2 else ''
            if played_dest == theo_dest:
                return 'novelty'  # Same destination, probably reasonable
        
        # Default to inaccuracy for unknown deviations
        return 'inaccuracy'
    
    def _assess_novelty(self, deviation: Optional[DeviationPoint], 
                        theoretical_depth: int, game_length: int) -> str:
        """Provide an overall assessment of the game's novelty."""
        if deviation is None:
            if theoretical_depth >= game_length:
                return "Fully theoretical game"
            return "No significant deviation detected"
        
        if theoretical_depth >= 20:
            return f"Deep theoretical preparation until move {deviation.move_number}"
        elif theoretical_depth >= 10:
            return f"Standard opening play with deviation at move {deviation.move_number}"
        else:
            return f"Early deviation from theory at move {deviation.move_number}"
    
    def _find_similar_games(self, moves: List[str]) -> List[str]:
        """Find games with similar opening sequences."""
        # Placeholder - would query a game database in production
        return []
    
    def clear_cache(self):
        """Clear the analysis cache."""
        with self._cache_lock:
            self._cache.clear()
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get statistics about the cache."""
        with self._cache_lock:
            return {
                'size': len(self._cache),
                'pending': len(self._pending_analyses)
            }


def compare_lines(
    game_moves: List[str], 
    theoretical_line: List[str]
) -> Tuple[int, List[Tuple[int, str, str]]]:
    """Compare a game against a theoretical line.
    
    Returns:
        Tuple of (divergence_point, list of differences)
    """
    differences = []
    divergence_point = -1
    
    max_len = max(len(game_moves), len(theoretical_line))
    
    for i in range(max_len):
        game_move = game_moves[i] if i < len(game_moves) else None
        theo_move = theoretical_line[i] if i < len(theoretical_line) else None
        
        if game_move != theo_move:
            if divergence_point == -1:
                divergence_point = i
            differences.append((i, game_move or "(none)", theo_move or "(none)"))
    
    return divergence_point, differences

"""Opening book database and lookup functionality."""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass
class OpeningLine:
    """Represents a chess opening line."""
    eco_code: str
    name: str
    moves: List[str]
    win_rate_white: float
    win_rate_black: float
    draw_rate: float
    frequency: int  # How often played in grandmaster games


class OpeningBook:
    """Chess opening book with ECO classification."""
    
    def __init__(self, book_path: Optional[Path] = None):
        self.openings: Dict[str, OpeningLine] = {}
        self.position_map: Dict[str, List[str]] = {}  # FEN -> list of ECO codes
        self.move_tree: Dict[str, Dict] = {}  # Nested dict for move sequences
        
        if book_path and book_path.exists():
            self.load_book(book_path)
        else:
            self._initialize_default_openings()
    
    def _initialize_default_openings(self) -> None:
        """Initialize with common opening lines."""
        default_openings = [
            OpeningLine(
                eco_code="C50",
                name="Italian Game",
                moves=["e4", "e5", "Nf3", "Nc6", "Bc4"],
                win_rate_white=0.38,
                win_rate_black=0.28,
                draw_rate=0.34,
                frequency=125000
            ),
            OpeningLine(
                eco_code="B20",
                name="Sicilian Defense",
                moves=["e4", "c5"],
                win_rate_white=0.35,
                win_rate_black=0.32,
                draw_rate=0.33,
                frequency=450000
            ),
            OpeningLine(
                eco_code="D30",
                name="Queen's Gambit Declined",
                moves=["d4", "d5", "c4", "e6"],
                win_rate_white=0.36,
                win_rate_black=0.27,
                draw_rate=0.37,
                frequency=180000
            ),
            OpeningLine(
                eco_code="C65",
                name="Ruy Lopez, Berlin Defense",
                moves=["e4", "e5", "Nf3", "Nc6", "Bb5", "Nf6"],
                win_rate_white=0.33,
                win_rate_black=0.25,
                draw_rate=0.42,
                frequency=95000
            ),
            OpeningLine(
                eco_code="E20",
                name="Nimzo-Indian Defense",
                moves=["d4", "Nf6", "c4", "e6", "Nc3", "Bb4"],
                win_rate_white=0.34,
                win_rate_black=0.28,
                draw_rate=0.38,
                frequency=85000
            ),
        ]
        
        for opening in default_openings:
            self.add_opening(opening)
    
    def add_opening(self, opening: OpeningLine) -> None:
        """Add an opening line to the book."""
        self.openings[opening.eco_code] = opening
        self._add_to_move_tree(opening)
    
    def _add_to_move_tree(self, opening: OpeningLine) -> None:
        """Add opening moves to the search tree."""
        current = self.move_tree
        for move in opening.moves:
            if move not in current:
                current[move] = {}
            current = current[move]
        current["_eco"] = opening.eco_code
    
    def lookup_moves(self, moves: List[str]) -> Optional[OpeningLine]:
        """Look up opening by move sequence."""
        current = self.move_tree
        last_eco = None
        
        for move in moves:
            # Normalize move format before lookup
            normalized_move = self._normalize_move(move)
            
            if normalized_move not in current:
                # Try original move if normalized doesn't match
                if move not in current:
                    break
                normalized_move = move
            
            current = current[normalized_move]
            if "_eco" in current:
                last_eco = current["_eco"]
        
        if last_eco:
            return self.openings.get(last_eco)
        return None
    
    def _normalize_move(self, move: str) -> str:
        """Normalize move notation for consistent lookup."""
        # Remove check/checkmate symbols
        move = move.rstrip('+#')
        # Remove capture notation variants (handle both 'x' and ':')
        move = move.replace(':', 'x')
        # Handle castling notation variants
        if move in ('0-0', 'O-O', 'o-o'):
            return 'O-O'
        if move in ('0-0-0', 'O-O-O', 'o-o-o'):
            return 'O-O-O'
        return move
    
    def get_eco_code(self, moves: List[str]) -> Optional[str]:
        """Get ECO code for a move sequence."""
        opening = self.lookup_moves(moves)
        return opening.eco_code if opening else None
    
    def get_candidate_moves(self, moves: List[str]) -> List[Tuple[str, float]]:
        """Get theoretical candidate moves from current position.
        
        Returns list of (move, frequency_score) tuples.
        """
        current = self.move_tree
        
        for move in moves:
            normalized_move = self._normalize_move(move)
            if normalized_move not in current:
                if move not in current:
                    return []
                normalized_move = move
            current = current[normalized_move]
        
        candidates = []
        for key, subtree in current.items():
            if key.startswith("_"):
                continue
            # Calculate score based on subtree depth and connected openings
            score = self._calculate_move_score(subtree)
            candidates.append((key, score))
        
        return sorted(candidates, key=lambda x: -x[1])
    
    def _calculate_move_score(self, subtree: Dict) -> float:
        """Calculate importance score for a move subtree."""
        if not subtree:
            return 0.0
        
        score = 0.0
        eco_codes = self._collect_eco_codes(subtree)
        
        for eco in eco_codes:
            if eco in self.openings:
                opening = self.openings[eco]
                score += opening.frequency / 10000  # Normalize
        
        return min(score, 1.0)
    
    def _collect_eco_codes(self, subtree: Dict) -> List[str]:
        """Recursively collect all ECO codes in a subtree."""
        codes = []
        if "_eco" in subtree:
            codes.append(subtree["_eco"])
        
        for key, value in subtree.items():
            if key.startswith("_"):
                continue
            if isinstance(value, dict):
                codes.extend(self._collect_eco_codes(value))
        
        return codes
    
    def is_in_book(self, moves: List[str]) -> bool:
        """Check if move sequence is in the opening book."""
        current = self.move_tree
        
        for move in moves:
            normalized_move = self._normalize_move(move)
            if normalized_move not in current:
                if move not in current:
                    return False
                normalized_move = move
            current = current[normalized_move]
        
        return True
    
    def load_book(self, path: Path) -> None:
        """Load opening book from JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        for entry in data.get('openings', []):
            opening = OpeningLine(
                eco_code=entry['eco_code'],
                name=entry['name'],
                moves=entry['moves'],
                win_rate_white=entry.get('win_rate_white', 0.33),
                win_rate_black=entry.get('win_rate_black', 0.33),
                draw_rate=entry.get('draw_rate', 0.34),
                frequency=entry.get('frequency', 1000)
            )
            self.add_opening(opening)
    
    def save_book(self, path: Path) -> None:
        """Save opening book to JSON file."""
        data = {
            'openings': [
                {
                    'eco_code': o.eco_code,
                    'name': o.name,
                    'moves': o.moves,
                    'win_rate_white': o.win_rate_white,
                    'win_rate_black': o.win_rate_black,
                    'draw_rate': o.draw_rate,
                    'frequency': o.frequency
                }
                for o in self.openings.values()
            ]
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

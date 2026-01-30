"""Opening book database and lookup functionality."""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field
import json
from pathlib import Path


@dataclass
class OpeningLine:
    """Represents a theoretical opening line."""
    eco_code: str
    name: str
    moves: List[str]
    variations: List[str] = field(default_factory=list)
    frequency: float = 0.0  # How often played in master games
    win_rate_white: float = 0.5
    win_rate_black: float = 0.5
    draw_rate: float = 0.0
    
    @property
    def move_sequence(self) -> str:
        """Return moves as a single string."""
        return " ".join(self.moves)
    
    def matches_position(self, move_history: List[str]) -> bool:
        """Check if move history matches this opening."""
        if len(move_history) > len(self.moves):
            return False
        return self.moves[:len(move_history)] == move_history


class OpeningBook:
    """Database of chess openings with lookup capabilities."""
    
    def __init__(self, book_path: Optional[Path] = None):
        self.openings: Dict[str, OpeningLine] = {}
        self.move_tree: Dict[str, List[str]] = {}  # Maps position hash to possible moves
        
        if book_path and book_path.exists():
            self.load_book(book_path)
        else:
            self._initialize_common_openings()
    
    def _initialize_common_openings(self):
        """Initialize with common chess openings."""
        common_openings = [
            OpeningLine(
                eco_code="C50",
                name="Italian Game",
                moves=["e4", "e5", "Nf3", "Nc6", "Bc4"],
                frequency=0.08,
                win_rate_white=0.38,
                win_rate_black=0.28,
                draw_rate=0.34
            ),
            OpeningLine(
                eco_code="C60",
                name="Ruy Lopez",
                moves=["e4", "e5", "Nf3", "Nc6", "Bb5"],
                frequency=0.12,
                win_rate_white=0.36,
                win_rate_black=0.26,
                draw_rate=0.38
            ),
            OpeningLine(
                eco_code="B20",
                name="Sicilian Defense",
                moves=["e4", "c5"],
                variations=["Najdorf", "Dragon", "Scheveningen"],
                frequency=0.17,
                win_rate_white=0.35,
                win_rate_black=0.30,
                draw_rate=0.35
            ),
            OpeningLine(
                eco_code="D00",
                name="Queen's Pawn Game",
                moves=["d4", "d5"],
                frequency=0.10,
                win_rate_white=0.37,
                win_rate_black=0.27,
                draw_rate=0.36
            ),
            OpeningLine(
                eco_code="E00",
                name="Queen's Pawn Game: Indian Defense",
                moves=["d4", "Nf6"],
                frequency=0.15,
                win_rate_white=0.35,
                win_rate_black=0.28,
                draw_rate=0.37
            ),
            OpeningLine(
                eco_code="A00",
                name="King's Fianchetto Opening",
                moves=["g3"],
                frequency=0.02,
                win_rate_white=0.35,
                win_rate_black=0.30,
                draw_rate=0.35
            ),
            OpeningLine(
                eco_code="C00",
                name="French Defense",
                moves=["e4", "e6"],
                frequency=0.06,
                win_rate_white=0.36,
                win_rate_black=0.28,
                draw_rate=0.36
            ),
            OpeningLine(
                eco_code="B00",
                name="Caro-Kann Defense",
                moves=["e4", "c6"],
                frequency=0.05,
                win_rate_white=0.35,
                win_rate_black=0.27,
                draw_rate=0.38
            ),
        ]
        
        for opening in common_openings:
            self.add_opening(opening)
    
    def add_opening(self, opening: OpeningLine):
        """Add an opening to the book."""
        key = self._generate_key(opening.moves)
        self.openings[key] = opening
        self._update_move_tree(opening.moves)
    
    def _generate_key(self, moves: List[str]) -> str:
        """Generate a unique key for a move sequence."""
        return "|".join(moves)
    
    def _update_move_tree(self, moves: List[str]):
        """Update the move tree with a sequence of moves."""
        for i in range(len(moves)):
            prefix = self._generate_key(moves[:i]) if i > 0 else "start"
            if prefix not in self.move_tree:
                self.move_tree[prefix] = []
            if moves[i] not in self.move_tree[prefix]:
                self.move_tree[prefix].append(moves[i])
    
    def lookup(self, move_history: List[str]) -> Optional[OpeningLine]:
        """Look up the current opening based on move history."""
        key = self._generate_key(move_history)
        if key in self.openings:
            return self.openings[key]
        
        # Check for partial matches (we're in an opening but not at a named position)
        for opening_key, opening in self.openings.items():
            if opening.matches_position(move_history):
                return opening
        
        return None
    
    def get_book_moves(self, move_history: List[str]) -> List[Tuple[str, float]]:
        """Get theoretical moves for the current position with their frequencies."""
        prefix = self._generate_key(move_history) if move_history else "start"
        
        if prefix not in self.move_tree:
            return []
        
        moves = self.move_tree[prefix]
        # Return moves with estimated frequencies (simplified)
        return [(move, 1.0 / len(moves)) for move in moves]
    
    def is_in_book(self, move_history: List[str]) -> bool:
        """Check if the current position is still in theoretical opening book."""
        return self.lookup(move_history) is not None or self._has_book_continuation(move_history)
    
    def _has_book_continuation(self, move_history: List[str]) -> bool:
        """Check if there are book moves from this position."""
        prefix = self._generate_key(move_history) if move_history else "start"
        return prefix in self.move_tree
    
    def load_book(self, path: Path):
        """Load opening book from a JSON file."""
        with open(path, 'r') as f:
            data = json.load(f)
        
        for entry in data.get('openings', []):
            opening = OpeningLine(
                eco_code=entry['eco_code'],
                name=entry['name'],
                moves=entry['moves'],
                variations=entry.get('variations', []),
                frequency=entry.get('frequency', 0.0),
                win_rate_white=entry.get('win_rate_white', 0.5),
                win_rate_black=entry.get('win_rate_black', 0.5),
                draw_rate=entry.get('draw_rate', 0.0)
            )
            self.add_opening(opening)
    
    def save_book(self, path: Path):
        """Save opening book to a JSON file."""
        data = {
            'openings': [
                {
                    'eco_code': o.eco_code,
                    'name': o.name,
                    'moves': o.moves,
                    'variations': o.variations,
                    'frequency': o.frequency,
                    'win_rate_white': o.win_rate_white,
                    'win_rate_black': o.win_rate_black,
                    'draw_rate': o.draw_rate
                }
                for o in self.openings.values()
            ]
        }
        
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)

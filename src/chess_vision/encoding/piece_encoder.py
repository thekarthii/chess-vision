"""Piece encoding utilities for chess board representation."""

import torch
from typing import Dict, Optional, Tuple

# Piece type mappings
PIECE_TYPES = ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k']
PIECE_TO_INDEX: Dict[str, int] = {piece: idx for idx, piece in enumerate(PIECE_TYPES)}
INDEX_TO_PIECE: Dict[int, str] = {idx: piece for idx, piece in enumerate(PIECE_TYPES)}

# Piece values for material calculation
PIECE_VALUES = {
    'P': 1.0, 'N': 3.0, 'B': 3.25, 'R': 5.0, 'Q': 9.0, 'K': 0.0,
    'p': -1.0, 'n': -3.0, 'b': -3.25, 'r': -5.0, 'q': -9.0, 'k': 0.0
}

# Piece mobility weights (used for influence calculations)
PIECE_MOBILITY = {
    'P': 1.0, 'N': 8.0, 'B': 13.0, 'R': 14.0, 'Q': 27.0, 'K': 8.0,
    'p': 1.0, 'n': 8.0, 'b': 13.0, 'r': 14.0, 'q': 27.0, 'k': 8.0
}


class PieceEncoder:
    """Handles encoding of individual chess pieces."""
    
    def __init__(self, num_piece_types: int = 12):
        self.num_piece_types = num_piece_types
        self.piece_to_index = PIECE_TO_INDEX.copy()
        self.index_to_piece = INDEX_TO_PIECE.copy()
    
    def encode_piece(self, piece: str) -> int:
        """Encode a piece character to its index."""
        if piece not in self.piece_to_index:
            raise ValueError(f"Unknown piece: {piece}")
        return self.piece_to_index[piece]
    
    def decode_piece(self, index: int) -> str:
        """Decode a piece index to its character."""
        if index not in self.index_to_piece:
            raise ValueError(f"Unknown piece index: {index}")
        return self.index_to_piece[index]
    
    def one_hot_encode(self, piece: str) -> torch.Tensor:
        """Create one-hot encoding for a piece."""
        encoding = torch.zeros(self.num_piece_types)
        if piece in self.piece_to_index:
            encoding[self.piece_to_index[piece]] = 1.0
        return encoding
    
    def is_white_piece(self, piece: str) -> bool:
        """Check if piece belongs to white."""
        return piece.isupper()
    
    def is_black_piece(self, piece: str) -> bool:
        """Check if piece belongs to black."""
        return piece.islower()
    
    def get_piece_value(self, piece: str) -> float:
        """Get the material value of a piece."""
        return PIECE_VALUES.get(piece, 0.0)
    
    def get_piece_mobility(self, piece: str) -> float:
        """Get the mobility weight of a piece type."""
        return PIECE_MOBILITY.get(piece, 0.0)
    
    def get_piece_color_index(self, piece: str) -> int:
        """Get color index (0 for white, 1 for black)."""
        return 0 if self.is_white_piece(piece) else 1


class SquareEncoder:
    """Handles encoding of board squares."""
    
    FILES = 'abcdefgh'
    RANKS = '12345678'
    
    def __init__(self):
        self._square_to_index = {}
        self._index_to_square = {}
        self._build_mappings()
    
    def _build_mappings(self):
        """Build square to index mappings."""
        idx = 0
        for rank in self.RANKS:
            for file in self.FILES:
                square = f"{file}{rank}"
                self._square_to_index[square] = idx
                self._index_to_square[idx] = square
                idx += 1
    
    def square_to_index(self, square: str) -> int:
        """Convert algebraic notation to index (0-63)."""
        if square not in self._square_to_index:
            raise ValueError(f"Invalid square: {square}")
        return self._square_to_index[square]
    
    def index_to_square(self, index: int) -> str:
        """Convert index (0-63) to algebraic notation."""
        if index not in self._index_to_square:
            raise ValueError(f"Invalid index: {index}")
        return self._index_to_square[index]
    
    def square_to_coords(self, square: str) -> Tuple[int, int]:
        """Convert algebraic notation to (row, col) coordinates."""
        file = square[0]
        rank = square[1]
        col = self.FILES.index(file)
        row = int(rank) - 1
        return (row, col)
    
    def coords_to_square(self, row: int, col: int) -> str:
        """Convert (row, col) coordinates to algebraic notation."""
        if not (0 <= row < 8 and 0 <= col < 8):
            raise ValueError(f"Invalid coordinates: ({row}, {col})")
        return f"{self.FILES[col]}{row + 1}"
    
    def index_to_coords(self, index: int) -> Tuple[int, int]:
        """Convert index (0-63) to (row, col) coordinates."""
        square = self.index_to_square(index)
        return self.square_to_coords(square)
    
    def coords_to_index(self, row: int, col: int) -> int:
        """Convert (row, col) coordinates to index (0-63)."""
        square = self.coords_to_square(row, col)
        return self.square_to_index(square)
    
    def is_light_square(self, square: str) -> bool:
        """Check if a square is light-colored."""
        row, col = self.square_to_coords(square)
        return (row + col) % 2 == 1
    
    def is_dark_square(self, square: str) -> bool:
        """Check if a square is dark-colored."""
        return not self.is_light_square(square)
    
    def get_diagonal_color(self, square: str) -> int:
        """Get diagonal color index (0 for dark, 1 for light)."""
        return 1 if self.is_light_square(square) else 0


# Global instances for convenience
default_piece_encoder = PieceEncoder()
default_square_encoder = SquareEncoder()

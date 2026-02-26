"""Piece encoding utilities for chess representation.

This module provides utilities for encoding individual chess pieces
into numerical representations for neural network processing.
"""

from typing import Optional, Dict, Tuple
from enum import IntEnum

import chess


class PieceIndex(IntEnum):
    """Integer indices for chess pieces.
    
    Provides a consistent numerical mapping for all piece types,
    with separate indices for white and black pieces.
    """
    WHITE_PAWN = 0
    WHITE_KNIGHT = 1
    WHITE_BISHOP = 2
    WHITE_ROOK = 3
    WHITE_QUEEN = 4
    WHITE_KING = 5
    BLACK_PAWN = 6
    BLACK_KNIGHT = 7
    BLACK_BISHOP = 8
    BLACK_ROOK = 9
    BLACK_QUEEN = 10
    BLACK_KING = 11
    EMPTY = 12


class PieceEncoder:
    """Encodes chess pieces into numerical representations.
    
    Provides bidirectional mapping between chess.Piece objects and
    integer indices suitable for embedding layers or one-hot encoding.
    
    Attributes:
        include_empty: Whether to include an index for empty squares.
        num_classes: Total number of piece classes (12 or 13 with empty).
    
    Example:
        >>> encoder = PieceEncoder()
        >>> piece = chess.Piece(chess.QUEEN, chess.WHITE)
        >>> encoder.encode(piece)
        4
        >>> encoder.decode(4)
        Piece.from_symbol('Q')
    """
    
    # Piece values for material evaluation
    PIECE_VALUES: Dict[chess.PieceType, float] = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.25,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,  # King has no material value
    }
    
    def __init__(self, include_empty: bool = True) -> None:
        """Initialize the piece encoder.
        
        Args:
            include_empty: If True, includes an index for empty squares.
        """
        self.include_empty = include_empty
        self.num_classes = 13 if include_empty else 12
        
        # Build encoding lookup table
        self._encode_map: Dict[Tuple[chess.PieceType, chess.Color], int] = {}
        self._decode_map: Dict[int, Optional[chess.Piece]] = {}
        
        self._build_mappings()
    
    def _build_mappings(self) -> None:
        """Build the encoding and decoding lookup tables."""
        piece_types = [chess.PAWN, chess.KNIGHT, chess.BISHOP,
                       chess.ROOK, chess.QUEEN, chess.KING]
        
        for i, piece_type in enumerate(piece_types):
            # White pieces: indices 0-5
            self._encode_map[(piece_type, chess.WHITE)] = i
            self._decode_map[i] = chess.Piece(piece_type, chess.WHITE)
            
            # Black pieces: indices 6-11
            self._encode_map[(piece_type, chess.BLACK)] = i + 6
            self._decode_map[i + 6] = chess.Piece(piece_type, chess.BLACK)
        
        # Empty square: index 12
        if self.include_empty:
            self._decode_map[12] = None
    
    def encode(self, piece: Optional[chess.Piece]) -> int:
        """Encode a chess piece to an integer index.
        
        Args:
            piece: A chess.Piece object, or None for empty squares.
            
        Returns:
            An integer index representing the piece.
            
        Raises:
            ValueError: If piece is None and include_empty is False.
        """
        if piece is None:
            if not self.include_empty:
                raise ValueError("Cannot encode empty square when include_empty=False")
            return PieceIndex.EMPTY
        
        return self._encode_map[(piece.piece_type, piece.color)]
    
    def decode(self, index: int) -> Optional[chess.Piece]:
        """Decode an integer index back to a chess piece.
        
        Args:
            index: An integer index (0-12).
            
        Returns:
            A chess.Piece object, or None for empty squares.
            
        Raises:
            KeyError: If the index is out of valid range.
        """
        return self._decode_map[index]
    
    def get_piece_value(self, piece: Optional[chess.Piece]) -> float:
        """Get the material value of a piece.
        
        Args:
            piece: A chess piece, or None for empty squares.
            
        Returns:
            The material value (positive for white, negative for black).
        """
        if piece is None:
            return 0.0
        
        value = self.PIECE_VALUES[piece.piece_type]
        return value if piece.color == chess.WHITE else -value
    
    def encode_board_squares(self, board: chess.Board) -> list[int]:
        """Encode all 64 squares of a board.
        
        Args:
            board: A chess.Board object.
            
        Returns:
            A list of 64 integer indices, in square order (a1, b1, ..., h8).
        """
        return [self.encode(board.piece_at(sq)) for sq in chess.SQUARES]
    
    def get_piece_symbol(self, index: int) -> str:
        """Get the FEN symbol for a piece index.
        
        Args:
            index: An integer piece index.
            
        Returns:
            The FEN symbol (e.g., 'K', 'q', '.') for the piece.
        """
        piece = self.decode(index)
        if piece is None:
            return '.'
        return piece.symbol()
    
    @staticmethod
    def from_symbol(symbol: str) -> Optional[chess.Piece]:
        """Create a piece from its FEN symbol.
        
        Args:
            symbol: A FEN piece symbol (e.g., 'K', 'q', '.').
            
        Returns:
            A chess.Piece object, or None for empty/invalid symbols.
        """
        if symbol == '.' or symbol == ' ':
            return None
        try:
            return chess.Piece.from_symbol(symbol)
        except ValueError:
            return None

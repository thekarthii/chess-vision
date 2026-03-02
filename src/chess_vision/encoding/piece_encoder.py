"""Piece encoding utilities for chess representation.

This module provides functions to encode individual chess pieces
into numerical representations for neural network processing.
"""

from typing import Dict, Optional, Tuple

import chess


class PieceEncoder:
    """Encodes chess pieces into numerical representations.
    
    Provides multiple encoding schemes for pieces including one-hot,
    integer indices, and signed representations (positive for white,
    negative for black).
    
    Attributes:
        PIECE_VALUES: Standard piece values for evaluation.
        PIECE_SYMBOLS: Unicode symbols for piece visualization.
    """
    
    # Standard piece values (centipawns)
    PIECE_VALUES: Dict[chess.PieceType, int] = {
        chess.PAWN: 100,
        chess.KNIGHT: 320,
        chess.BISHOP: 330,
        chess.ROOK: 500,
        chess.QUEEN: 900,
        chess.KING: 20000,
    }
    
    # Unicode piece symbols
    PIECE_SYMBOLS: Dict[Tuple[chess.PieceType, chess.Color], str] = {
        (chess.PAWN, chess.WHITE): '♙',
        (chess.KNIGHT, chess.WHITE): '♘',
        (chess.BISHOP, chess.WHITE): '♗',
        (chess.ROOK, chess.WHITE): '♖',
        (chess.QUEEN, chess.WHITE): '♕',
        (chess.KING, chess.WHITE): '♔',
        (chess.PAWN, chess.BLACK): '♟',
        (chess.KNIGHT, chess.BLACK): '♞',
        (chess.BISHOP, chess.BLACK): '♝',
        (chess.ROOK, chess.BLACK): '♜',
        (chess.QUEEN, chess.BLACK): '♛',
        (chess.KING, chess.BLACK): '♚',
    }
    
    def __init__(self, normalize_values: bool = True) -> None:
        """Initialize the piece encoder.
        
        Args:
            normalize_values: If True, normalize piece values to [-1, 1] range.
        """
        self.normalize_values = normalize_values
        self._max_value = max(self.PIECE_VALUES.values())
    
    def to_index(self, piece: chess.Piece) -> int:
        """Convert a piece to a unique index.
        
        Args:
            piece: A chess.Piece object.
            
        Returns:
            An integer index in range [0, 11] representing the piece.
            Indices 0-5 are white pieces, 6-11 are black pieces.
            
        Example:
            >>> encoder = PieceEncoder()
            >>> encoder.to_index(chess.Piece(chess.PAWN, chess.WHITE))
            0
            >>> encoder.to_index(chess.Piece(chess.PAWN, chess.BLACK))
            6
        """
        base_index = piece.piece_type - 1  # piece_type is 1-indexed
        if piece.color == chess.BLACK:
            base_index += 6
        return base_index
    
    def from_index(self, index: int) -> chess.Piece:
        """Convert an index back to a piece.
        
        Args:
            index: An integer index in range [0, 11].
            
        Returns:
            The corresponding chess.Piece object.
            
        Raises:
            ValueError: If index is out of valid range.
        """
        if not 0 <= index <= 11:
            raise ValueError(f"Index must be in range [0, 11], got {index}")
        
        color = chess.WHITE if index < 6 else chess.BLACK
        piece_type = (index % 6) + 1
        return chess.Piece(piece_type, color)
    
    def to_signed_value(self, piece: Optional[chess.Piece]) -> float:
        """Convert a piece to a signed numerical value.
        
        Args:
            piece: A chess.Piece object, or None for empty square.
            
        Returns:
            A float value. Positive for white, negative for black.
            Returns 0.0 for empty squares.
        """
        if piece is None:
            return 0.0
        
        value = float(self.PIECE_VALUES[piece.piece_type])
        
        if piece.color == chess.BLACK:
            value = -value
        
        if self.normalize_values:
            value /= self._max_value
        
        return value
    
    def to_one_hot(self, piece: Optional[chess.Piece]) -> list[float]:
        """Convert a piece to a one-hot encoded vector.
        
        Args:
            piece: A chess.Piece object, or None for empty square.
            
        Returns:
            A list of 13 floats (12 piece types + 1 for empty).
        """
        one_hot = [0.0] * 13
        
        if piece is None:
            one_hot[12] = 1.0
        else:
            one_hot[self.to_index(piece)] = 1.0
        
        return one_hot
    
    def get_symbol(self, piece: chess.Piece) -> str:
        """Get the Unicode symbol for a piece.
        
        Args:
            piece: A chess.Piece object.
            
        Returns:
            The Unicode chess symbol for this piece.
        """
        return self.PIECE_SYMBOLS[(piece.piece_type, piece.color)]
    
    def get_value(self, piece: chess.Piece) -> int:
        """Get the standard value of a piece in centipawns.
        
        Args:
            piece: A chess.Piece object.
            
        Returns:
            The piece value in centipawns.
        """
        return self.PIECE_VALUES[piece.piece_type]

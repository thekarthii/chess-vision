"""Chess position encoding utilities.

This module provides various encoding strategies for converting chess
positions into numerical representations suitable for neural network processing.

Classes:
    TensorEncoder: Converts board positions to multi-channel tensors.
    PieceEncoder: Encodes individual pieces to integer indices.
    PieceIndex: Enum defining piece index constants.

Example:
    >>> from chess_vision.encoding import TensorEncoder, PieceEncoder
    >>> import chess
    >>> 
    >>> # Encode a full board position
    >>> tensor_enc = TensorEncoder(device='cuda')
    >>> board = chess.Board()
    >>> tensor = tensor_enc.encode(board)
    >>> 
    >>> # Encode individual pieces
    >>> piece_enc = PieceEncoder()
    >>> idx = piece_enc.encode(chess.Piece(chess.QUEEN, chess.WHITE))
"""

from chess_vision.encoding.tensor_encoder import TensorEncoder
from chess_vision.encoding.piece_encoder import PieceEncoder, PieceIndex

__all__ = [
    'TensorEncoder',
    'PieceEncoder',
    'PieceIndex',
]

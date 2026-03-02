"""Board conversion utilities for chess-vision.

This module provides utilities for converting between different
chess board representations including FEN strings, tensor formats,
and visualization-ready formats.
"""

from typing import List, Optional, Tuple, Union

import numpy as np
import torch
import chess

from .tensor_encoder import TensorEncoder
from .piece_encoder import PieceEncoder


class BoardConverter:
    """Converts between different chess board representations.
    
    Provides a unified interface for converting chess positions between
    FEN strings, python-chess Board objects, tensor representations,
    and numpy arrays.
    
    Attributes:
        tensor_encoder: The TensorEncoder instance used for tensor conversion.
        piece_encoder: The PieceEncoder instance used for piece encoding.
    
    Example:
        >>> converter = BoardConverter(device='cuda')
        >>> tensor = converter.fen_to_tensor('rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1')
        >>> tensor.shape
        torch.Size([14, 8, 8])
    """
    
    def __init__(
        self,
        device: Union[str, torch.device] = 'cpu',
        dtype: torch.dtype = torch.float32,
        include_extras: bool = True
    ) -> None:
        """Initialize the board converter.
        
        Args:
            device: The torch device for tensor placement.
            dtype: The data type for tensor values.
            include_extras: Whether to include extra channels in tensor output.
        """
        self.tensor_encoder = TensorEncoder(
            device=device,
            dtype=dtype,
            include_extras=include_extras
        )
        self.piece_encoder = PieceEncoder(normalize_values=True)
        self.device = torch.device(device)
        self.dtype = dtype
    
    def fen_to_tensor(self, fen: str) -> torch.Tensor:
        """Convert a FEN string to tensor representation.
        
        Args:
            fen: A FEN string representing a chess position.
            
        Returns:
            A tensor of shape (num_channels, 8, 8).
            
        Raises:
            ValueError: If the FEN string is invalid.
        """
        try:
            board = chess.Board(fen)
        except ValueError as e:
            raise ValueError(f"Invalid FEN string: {fen}") from e
        
        return self.tensor_encoder.encode(board)
    
    def tensor_to_fen(self, tensor: torch.Tensor) -> str:
        """Convert a tensor representation back to FEN.
        
        Args:
            tensor: A tensor of shape (num_channels, 8, 8).
            
        Returns:
            A FEN string representing the position.
            
        Note:
            This is a lossy conversion - move history and some state
            information may not be preserved.
        """
        board = self.tensor_encoder.decode(tensor)
        return board.fen()
    
    def board_to_tensor(self, board: chess.Board) -> torch.Tensor:
        """Convert a chess.Board to tensor representation.
        
        Args:
            board: A python-chess Board object.
            
        Returns:
            A tensor of shape (num_channels, 8, 8).
        """
        return self.tensor_encoder.encode(board)
    
    def tensor_to_board(self, tensor: torch.Tensor) -> chess.Board:
        """Convert a tensor back to a chess.Board.
        
        Args:
            tensor: A tensor of shape (num_channels, 8, 8).
            
        Returns:
            A chess.Board object.
        """
        return self.tensor_encoder.decode(tensor)
    
    def board_to_numpy(self, board: chess.Board) -> np.ndarray:
        """Convert a chess.Board to a numpy array.
        
        Args:
            board: A python-chess Board object.
            
        Returns:
            A numpy array of shape (num_channels, 8, 8).
        """
        tensor = self.tensor_encoder.encode(board)
        return tensor.cpu().numpy()
    
    def numpy_to_board(self, array: np.ndarray) -> chess.Board:
        """Convert a numpy array back to a chess.Board.
        
        Args:
            array: A numpy array of shape (num_channels, 8, 8).
            
        Returns:
            A chess.Board object.
        """
        tensor = torch.from_numpy(array).to(self.device)
        return self.tensor_encoder.decode(tensor)
    
    def board_to_value_grid(
        self,
        board: chess.Board,
        normalize: bool = True
    ) -> np.ndarray:
        """Convert a board to a grid of piece values.
        
        Creates an 8x8 grid where each cell contains the signed value
        of the piece on that square (positive for white, negative for black).
        
        Args:
            board: A python-chess Board object.
            normalize: If True, normalize values to [-1, 1] range.
            
        Returns:
            A numpy array of shape (8, 8) with piece values.
        """
        encoder = PieceEncoder(normalize_values=normalize)
        grid = np.zeros((8, 8), dtype=np.float32)
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            row = square // 8
            col = square % 8
            grid[row, col] = encoder.to_signed_value(piece)
        
        return grid
    
    def batch_fen_to_tensor(self, fens: List[str]) -> torch.Tensor:
        """Convert multiple FEN strings to a batched tensor.
        
        Args:
            fens: List of FEN strings.
            
        Returns:
            A tensor of shape (batch_size, num_channels, 8, 8).
        """
        boards = [chess.Board(fen) for fen in fens]
        return self.tensor_encoder.encode_batch(boards)
    
    def get_piece_positions(
        self,
        board: chess.Board,
        piece_type: Optional[chess.PieceType] = None,
        color: Optional[chess.Color] = None
    ) -> List[Tuple[int, int]]:
        """Get positions of pieces matching the given criteria.
        
        Args:
            board: A python-chess Board object.
            piece_type: Filter by piece type, or None for all types.
            color: Filter by color, or None for both colors.
            
        Returns:
            List of (row, col) tuples for matching pieces.
        """
        positions: List[Tuple[int, int]] = []
        
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is None:
                continue
            
            if piece_type is not None and piece.piece_type != piece_type:
                continue
            
            if color is not None and piece.color != color:
                continue
            
            row = square // 8
            col = square % 8
            positions.append((row, col))
        
        return positions

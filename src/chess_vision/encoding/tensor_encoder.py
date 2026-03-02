"""Tensor encoding utilities for chess board representation.

This module provides functions to convert chess board states into
tensor representations suitable for neural network processing.
"""

from typing import Optional, Tuple, Union

import numpy as np
import torch
import chess


class TensorEncoder:
    """Encodes chess board positions into tensor format.
    
    The encoder converts chess.Board objects into multi-channel tensor
    representations where each channel represents a different piece type
    and color combination.
    
    Attributes:
        device: The torch device to place tensors on.
        dtype: The data type for tensor values.
        num_channels: Number of channels in the output tensor (12 for pieces + extras).
    
    Example:
        >>> encoder = TensorEncoder(device='cuda')
        >>> board = chess.Board()
        >>> tensor = encoder.encode(board)
        >>> tensor.shape
        torch.Size([14, 8, 8])
    """
    
    # Piece to channel index mapping
    PIECE_CHANNELS: dict[chess.PieceType, int] = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }
    
    NUM_PIECE_CHANNELS: int = 12  # 6 piece types * 2 colors
    NUM_EXTRA_CHANNELS: int = 2   # castling rights, en passant, etc.
    
    def __init__(
        self,
        device: Union[str, torch.device] = 'cpu',
        dtype: torch.dtype = torch.float32,
        include_extras: bool = True
    ) -> None:
        """Initialize the tensor encoder.
        
        Args:
            device: The torch device for tensor placement ('cpu', 'cuda', etc.).
            dtype: The data type for tensor values.
            include_extras: Whether to include extra channels for game state.
        """
        self.device = torch.device(device)
        self.dtype = dtype
        self.include_extras = include_extras
        self.num_channels = self.NUM_PIECE_CHANNELS
        if include_extras:
            self.num_channels += self.NUM_EXTRA_CHANNELS
    
    def encode(self, board: chess.Board) -> torch.Tensor:
        """Encode a chess board into a tensor representation.
        
        Args:
            board: A python-chess Board object representing the position.
            
        Returns:
            A tensor of shape (num_channels, 8, 8) representing the board state.
            Channels 0-5: White pieces (pawn, knight, bishop, rook, queen, king)
            Channels 6-11: Black pieces (pawn, knight, bishop, rook, queen, king)
            Channels 12-13: Extra information (if include_extras=True)
        """
        tensor = torch.zeros(
            (self.num_channels, 8, 8),
            dtype=self.dtype,
            device=self.device
        )
        
        # Encode pieces
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                channel = self._get_channel_index(piece)
                row, col = self._square_to_coords(square)
                tensor[channel, row, col] = 1.0
        
        # Encode extra channels
        if self.include_extras:
            self._encode_extras(tensor, board)
        
        return tensor
    
    def encode_batch(
        self,
        boards: list[chess.Board]
    ) -> torch.Tensor:
        """Encode multiple boards into a batched tensor.
        
        Args:
            boards: List of chess.Board objects to encode.
            
        Returns:
            A tensor of shape (batch_size, num_channels, 8, 8).
        """
        tensors = [self.encode(board) for board in boards]
        return torch.stack(tensors, dim=0)
    
    def _get_channel_index(self, piece: chess.Piece) -> int:
        """Get the channel index for a given piece.
        
        Args:
            piece: A chess.Piece object.
            
        Returns:
            The channel index for this piece type and color.
        """
        base_channel = self.PIECE_CHANNELS[piece.piece_type]
        if piece.color == chess.BLACK:
            base_channel += 6
        return base_channel
    
    @staticmethod
    def _square_to_coords(square: chess.Square) -> Tuple[int, int]:
        """Convert a square index to row, column coordinates.
        
        Args:
            square: A chess square index (0-63).
            
        Returns:
            Tuple of (row, col) where row 0 is rank 1.
        """
        row = square // 8
        col = square % 8
        return row, col
    
    def _encode_extras(
        self,
        tensor: torch.Tensor,
        board: chess.Board
    ) -> None:
        """Encode extra game state information into the tensor.
        
        Args:
            tensor: The tensor to modify in-place.
            board: The chess board to extract extra info from.
        """
        # Channel 12: Side to move (1.0 if white, 0.0 if black)
        if board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0
        
        # Channel 13: En passant square
        if board.ep_square is not None:
            row, col = self._square_to_coords(board.ep_square)
            tensor[13, row, col] = 1.0
    
    def decode(
        self,
        tensor: torch.Tensor
    ) -> chess.Board:
        """Decode a tensor back into a chess board.
        
        Args:
            tensor: A tensor of shape (num_channels, 8, 8).
            
        Returns:
            A chess.Board object representing the decoded position.
            
        Note:
            This is a lossy operation - some board state information
            (like move history, castling rights) may not be fully recovered.
        """
        board = chess.Board(fen=None)  # Empty board
        
        tensor_cpu = tensor.cpu().numpy()
        
        for channel in range(self.NUM_PIECE_CHANNELS):
            piece_type = (channel % 6) + 1
            color = chess.WHITE if channel < 6 else chess.BLACK
            
            for row in range(8):
                for col in range(8):
                    if tensor_cpu[channel, row, col] > 0.5:
                        square = row * 8 + col
                        piece = chess.Piece(piece_type, color)
                        board.set_piece_at(square, piece)
        
        return board

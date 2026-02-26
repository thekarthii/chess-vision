"""Tensor encoding utilities for chess board states.

This module provides functionality to convert chess positions into
tensor representations suitable for neural network processing.
"""

from typing import Optional, Union, List

import torch
import numpy as np
import chess


class TensorEncoder:
    """Encodes chess board positions into tensor format.
    
    The encoder converts chess.Board objects into multi-channel tensors
    where each channel represents a specific piece type or game state feature.
    
    Attributes:
        device: The torch device to place tensors on.
        dtype: The data type for tensor values.
        num_channels: Number of channels in the output tensor (12 piece types + extras).
    
    Example:
        >>> encoder = TensorEncoder(device='cuda')
        >>> board = chess.Board()
        >>> tensor = encoder.encode(board)
        >>> tensor.shape
        torch.Size([18, 8, 8])
    """
    
    # Piece type to channel index mapping
    PIECE_CHANNELS: dict[chess.PieceType, int] = {
        chess.PAWN: 0,
        chess.KNIGHT: 1,
        chess.BISHOP: 2,
        chess.ROOK: 3,
        chess.QUEEN: 4,
        chess.KING: 5,
    }
    
    # Total channels: 6 white pieces + 6 black pieces + 6 auxiliary
    NUM_PIECE_CHANNELS: int = 12
    NUM_AUXILIARY_CHANNELS: int = 6
    TOTAL_CHANNELS: int = NUM_PIECE_CHANNELS + NUM_AUXILIARY_CHANNELS
    
    def __init__(
        self,
        device: Optional[Union[str, torch.device]] = None,
        dtype: torch.dtype = torch.float32
    ) -> None:
        """Initialize the tensor encoder.
        
        Args:
            device: Target device for tensors. Defaults to CPU if not specified.
            dtype: Data type for tensor values. Defaults to float32.
        """
        self.device = torch.device(device or 'cpu')
        self.dtype = dtype
        self.num_channels = self.TOTAL_CHANNELS
    
    def encode(self, board: chess.Board) -> torch.Tensor:
        """Encode a chess board into a tensor representation.
        
        Creates an 18-channel tensor where:
        - Channels 0-5: White pieces (pawn, knight, bishop, rook, queen, king)
        - Channels 6-11: Black pieces (pawn, knight, bishop, rook, queen, king)
        - Channel 12: Current player (1 if white to move, 0 if black)
        - Channel 13: Castling rights for current player
        - Channel 14: Opponent castling rights
        - Channel 15: En passant squares
        - Channel 16: Halfmove clock (normalized)
        - Channel 17: Fullmove number (normalized)
        
        Args:
            board: A python-chess Board object representing the current position.
            
        Returns:
            A tensor of shape (18, 8, 8) containing the encoded position.
        """
        tensor = torch.zeros(
            (self.num_channels, 8, 8),
            dtype=self.dtype,
            device=self.device
        )
        
        # Encode pieces
        self._encode_pieces(board, tensor)
        
        # Encode auxiliary information
        self._encode_auxiliary(board, tensor)
        
        return tensor
    
    def _encode_pieces(self, board: chess.Board, tensor: torch.Tensor) -> None:
        """Encode piece positions into the tensor.
        
        Args:
            board: The chess board to encode.
            tensor: The tensor to write piece positions into.
        """
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece is not None:
                channel = self._get_piece_channel(piece)
                rank = square // 8
                file = square % 8
                tensor[channel, rank, file] = 1.0
    
    def _get_piece_channel(self, piece: chess.Piece) -> int:
        """Get the channel index for a given piece.
        
        Args:
            piece: A chess piece object.
            
        Returns:
            The channel index for this piece type and color.
        """
        base_channel = self.PIECE_CHANNELS[piece.piece_type]
        if piece.color == chess.BLACK:
            base_channel += 6
        return base_channel
    
    def _encode_auxiliary(self, board: chess.Board, tensor: torch.Tensor) -> None:
        """Encode auxiliary game state information.
        
        Args:
            board: The chess board to encode.
            tensor: The tensor to write auxiliary data into.
        """
        # Channel 12: Side to move
        if board.turn == chess.WHITE:
            tensor[12, :, :] = 1.0
        
        # Channel 13: Current player castling rights
        self._encode_castling_rights(board, tensor, 13, board.turn)
        
        # Channel 14: Opponent castling rights
        self._encode_castling_rights(board, tensor, 14, not board.turn)
        
        # Channel 15: En passant square
        if board.ep_square is not None:
            rank = board.ep_square // 8
            file = board.ep_square % 8
            tensor[15, rank, file] = 1.0
        
        # Channel 16: Halfmove clock (normalized to 0-1, max 100)
        tensor[16, :, :] = min(board.halfmove_clock / 100.0, 1.0)
        
        # Channel 17: Fullmove number (normalized, max 200)
        tensor[17, :, :] = min(board.fullmove_number / 200.0, 1.0)
    
    def _encode_castling_rights(
        self,
        board: chess.Board,
        tensor: torch.Tensor,
        channel: int,
        color: chess.Color
    ) -> None:
        """Encode castling rights for a specific color.
        
        Args:
            board: The chess board.
            tensor: The tensor to write into.
            channel: The channel index for castling rights.
            color: The color to encode castling rights for.
        """
        if color == chess.WHITE:
            if board.has_kingside_castling_rights(chess.WHITE):
                tensor[channel, 0, 7] = 1.0
            if board.has_queenside_castling_rights(chess.WHITE):
                tensor[channel, 0, 0] = 1.0
        else:
            if board.has_kingside_castling_rights(chess.BLACK):
                tensor[channel, 7, 7] = 1.0
            if board.has_queenside_castling_rights(chess.BLACK):
                tensor[channel, 7, 0] = 1.0
    
    def encode_batch(self, boards: List[chess.Board]) -> torch.Tensor:
        """Encode multiple boards into a batched tensor.
        
        Args:
            boards: A list of chess.Board objects to encode.
            
        Returns:
            A tensor of shape (batch_size, 18, 8, 8).
        """
        tensors = [self.encode(board) for board in boards]
        return torch.stack(tensors, dim=0)
    
    def decode_piece_planes(self, tensor: torch.Tensor) -> dict[str, torch.Tensor]:
        """Extract individual piece planes from an encoded tensor.
        
        Args:
            tensor: An encoded board tensor of shape (18, 8, 8) or (B, 18, 8, 8).
            
        Returns:
            A dictionary mapping piece names to their corresponding planes.
        """
        piece_names = ['pawn', 'knight', 'bishop', 'rook', 'queen', 'king']
        result: dict[str, torch.Tensor] = {}
        
        for i, name in enumerate(piece_names):
            if tensor.dim() == 3:
                result[f'white_{name}'] = tensor[i]
                result[f'black_{name}'] = tensor[i + 6]
            else:
                result[f'white_{name}'] = tensor[:, i]
                result[f'black_{name}'] = tensor[:, i + 6]
        
        return result

"""Board to tensor conversion utilities.

This module handles the conversion between chess board representations
and tensor formats suitable for neural network input.
"""

import torch
import numpy as np
from typing import Optional, Tuple, Dict
import chess

from .piece_encoder import PieceEncoder
from .tensor_encoder import TensorEncoder


class BoardConverter:
    """Converts chess boards to neural network input tensors.
    
    Handles the complete pipeline from chess.Board to properly
    formatted tensors including piece positions, attack maps,
    and auxiliary features.
    """
    
    # Channel indices for the tensor representation
    PIECE_CHANNELS = 12  # 6 piece types x 2 colors
    ATTACK_CHANNELS = 2  # White and black attack maps
    SPECIAL_CHANNELS = 4  # Castling rights, en passant, etc.
    
    def __init__(
        self,
        include_attack_maps: bool = True,
        include_move_count: bool = True,
        device: Optional[torch.device] = None
    ):
        """Initialize the board converter.
        
        Args:
            include_attack_maps: Whether to include attack/defense maps
            include_move_count: Whether to include move count channel
            device: Target device for tensors
        """
        self.include_attack_maps = include_attack_maps
        self.include_move_count = include_move_count
        self.device = device or torch.device('cpu')
        
        self.piece_encoder = PieceEncoder()
        self.tensor_encoder = TensorEncoder()
        
        # Calculate total channels
        self.num_channels = self.PIECE_CHANNELS + self.SPECIAL_CHANNELS
        if include_attack_maps:
            self.num_channels += self.ATTACK_CHANNELS
        if include_move_count:
            self.num_channels += 1
    
    def board_to_tensor(self, board: chess.Board) -> torch.Tensor:
        """Convert a chess board to a tensor representation.
        
        Args:
            board: The chess board to convert
            
        Returns:
            Tensor of shape (num_channels, 8, 8)
        """
        channels = []
        
        # Piece position channels (12 channels)
        piece_channels = self._encode_pieces(board)
        channels.append(piece_channels)
        
        # Attack map channels (2 channels)
        if self.include_attack_maps:
            attack_channels = self._encode_attacks(board)
            channels.append(attack_channels)
        
        # Special state channels (4 channels)
        special_channels = self._encode_special_state(board)
        channels.append(special_channels)
        
        # Move count channel (1 channel)
        if self.include_move_count:
            move_channel = self._encode_move_count(board)
            channels.append(move_channel)
        
        # Concatenate all channels
        tensor = torch.cat(channels, dim=0)
        
        return tensor.to(self.device)
    
    def _encode_pieces(self, board: chess.Board) -> torch.Tensor:
        """Encode piece positions into channels.
        
        Returns:
            Tensor of shape (12, 8, 8)
        """
        channels = torch.zeros(12, 8, 8)
        
        piece_order = [
            (chess.PAWN, chess.WHITE),
            (chess.KNIGHT, chess.WHITE),
            (chess.BISHOP, chess.WHITE),
            (chess.ROOK, chess.WHITE),
            (chess.QUEEN, chess.WHITE),
            (chess.KING, chess.WHITE),
            (chess.PAWN, chess.BLACK),
            (chess.KNIGHT, chess.BLACK),
            (chess.BISHOP, chess.BLACK),
            (chess.ROOK, chess.BLACK),
            (chess.QUEEN, chess.BLACK),
            (chess.KING, chess.BLACK),
        ]
        
        for channel_idx, (piece_type, color) in enumerate(piece_order):
            for square in board.pieces(piece_type, color):
                row = square // 8
                col = square % 8
                channels[channel_idx, row, col] = 1.0
        
        return channels
    
    def _encode_attacks(self, board: chess.Board) -> torch.Tensor:
        """Encode attack maps for both colors.
        
        Returns:
            Tensor of shape (2, 8, 8)
        """
        channels = torch.zeros(2, 8, 8)
        
        for square in chess.SQUARES:
            row = square // 8
            col = square % 8
            
            # White attacks
            white_attackers = len(board.attackers(chess.WHITE, square))
            channels[0, row, col] = min(white_attackers / 4.0, 1.0)
            
            # Black attacks
            black_attackers = len(board.attackers(chess.BLACK, square))
            channels[1, row, col] = min(black_attackers / 4.0, 1.0)
        
        return channels
    
    def _encode_special_state(self, board: chess.Board) -> torch.Tensor:
        """Encode special board state (castling, en passant, turn).
        
        Returns:
            Tensor of shape (4, 8, 8)
        """
        channels = torch.zeros(4, 8, 8)
        
        # Castling rights encoded as full planes
        if board.has_kingside_castling_rights(chess.WHITE):
            channels[0, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            channels[1, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            channels[0, :, :] += 0.5
        if board.has_queenside_castling_rights(chess.BLACK):
            channels[1, :, :] += 0.5
        
        # En passant square
        if board.ep_square is not None:
            row = board.ep_square // 8
            col = board.ep_square % 8
            channels[2, row, col] = 1.0
        
        # Side to move
        if board.turn == chess.WHITE:
            channels[3, :, :] = 1.0
        
        return channels
    
    def _encode_move_count(self, board: chess.Board) -> torch.Tensor:
        """Encode move count as normalized channel.
        
        Returns:
            Tensor of shape (1, 8, 8)
        """
        channel = torch.zeros(1, 8, 8)
        
        # Normalize move count (assuming most games < 200 moves)
        normalized_count = min(board.fullmove_number / 100.0, 1.0)
        channel[0, :, :] = normalized_count
        
        return channel
    
    def batch_convert(
        self,
        boards: list
    ) -> torch.Tensor:
        """Convert multiple boards to a batched tensor.
        
        Args:
            boards: List of chess.Board objects
            
        Returns:
            Tensor of shape (batch_size, num_channels, 8, 8)
        """
        tensors = [self.board_to_tensor(board) for board in boards]
        return torch.stack(tensors, dim=0)
    
    def get_channel_info(self) -> Dict[str, Tuple[int, int]]:
        """Get information about channel layout.
        
        Returns:
            Dict mapping channel names to (start_idx, end_idx) tuples
        """
        info = {}
        idx = 0
        
        info['pieces'] = (idx, idx + self.PIECE_CHANNELS)
        idx += self.PIECE_CHANNELS
        
        if self.include_attack_maps:
            info['attacks'] = (idx, idx + self.ATTACK_CHANNELS)
            idx += self.ATTACK_CHANNELS
        
        info['special'] = (idx, idx + self.SPECIAL_CHANNELS)
        idx += self.SPECIAL_CHANNELS
        
        if self.include_move_count:
            info['move_count'] = (idx, idx + 1)
        
        return info

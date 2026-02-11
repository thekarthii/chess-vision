"""Tensor encoding for chess board states.

Provides efficient conversion between chess board representations
and neural network tensor formats.
"""

import torch
import numpy as np
from typing import Optional, List, Tuple, Union
from abc import ABC, abstractmethod


class BoardEncoder(ABC):
    """Abstract base class for board encoding strategies."""
    
    @abstractmethod
    def encode(self, board_state: any) -> torch.Tensor:
        """Encode a board state to tensor."""
        pass
    
    @abstractmethod
    def decode(self, tensor: torch.Tensor) -> any:
        """Decode a tensor back to board state."""
        pass
    
    @property
    @abstractmethod
    def num_channels(self) -> int:
        """Return number of channels in encoded tensor."""
        pass


class TensorEncoder(BoardEncoder):
    """Standard tensor encoder for chess positions.
    
    Encodes chess boards into multi-channel tensors suitable for CNN input.
    Uses 12 channels for pieces (6 piece types x 2 colors) plus additional
    channels for game state metadata.
    
    Channel layout:
        0-5: White pieces (P, N, B, R, Q, K)
        6-11: Black pieces (p, n, b, r, q, k)
        12: White's turn indicator
        13: Castling rights (white kingside)
        14: Castling rights (white queenside)
        15: Castling rights (black kingside)
        16: Castling rights (black queenside)
        17: En passant squares
    """
    
    PIECE_CHANNELS = {
        'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
        'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11
    }
    
    NUM_PIECE_CHANNELS = 12
    NUM_META_CHANNELS = 6
    TOTAL_CHANNELS = NUM_PIECE_CHANNELS + NUM_META_CHANNELS
    
    def __init__(
        self,
        include_meta: bool = True,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32
    ):
        """Initialize tensor encoder.
        
        Args:
            include_meta: Whether to include metadata channels (turn, castling, etc.)
            device: Target device for tensors
            dtype: Data type for tensors
        """
        self.include_meta = include_meta
        self.device = device or torch.device('cpu')
        self.dtype = dtype
    
    @property
    def num_channels(self) -> int:
        """Return number of channels in encoded tensor."""
        if self.include_meta:
            return self.TOTAL_CHANNELS
        return self.NUM_PIECE_CHANNELS
    
    def encode(self, board_state: dict) -> torch.Tensor:
        """Encode a board state dictionary to tensor.
        
        Args:
            board_state: Dictionary with keys:
                - 'pieces': 8x8 array of piece characters or None
                - 'turn': 'white' or 'black'
                - 'castling': dict with 'K', 'Q', 'k', 'q' boolean values
                - 'en_passant': tuple (row, col) or None
        
        Returns:
            Tensor of shape (C, 8, 8) where C is num_channels
        """
        tensor = torch.zeros(
            (self.num_channels, 8, 8),
            dtype=self.dtype,
            device=self.device
        )
        
        # Encode pieces
        pieces = board_state.get('pieces', [[None] * 8 for _ in range(8)])
        for row in range(8):
            for col in range(8):
                piece = pieces[row][col]
                if piece and piece in self.PIECE_CHANNELS:
                    channel = self.PIECE_CHANNELS[piece]
                    tensor[channel, row, col] = 1.0
        
        # Encode metadata if enabled
        if self.include_meta:
            # Turn indicator
            if board_state.get('turn') == 'white':
                tensor[12, :, :] = 1.0
            
            # Castling rights
            castling = board_state.get('castling', {})
            if castling.get('K', False):
                tensor[13, :, :] = 1.0
            if castling.get('Q', False):
                tensor[14, :, :] = 1.0
            if castling.get('k', False):
                tensor[15, :, :] = 1.0
            if castling.get('q', False):
                tensor[16, :, :] = 1.0
            
            # En passant
            en_passant = board_state.get('en_passant')
            if en_passant:
                row, col = en_passant
                tensor[17, row, col] = 1.0
        
        return tensor
    
    def encode_batch(
        self,
        board_states: List[dict]
    ) -> torch.Tensor:
        """Encode multiple board states to a batch tensor.
        
        Args:
            board_states: List of board state dictionaries
        
        Returns:
            Tensor of shape (N, C, 8, 8)
        """
        tensors = [self.encode(state) for state in board_states]
        return torch.stack(tensors, dim=0)
    
    def decode(self, tensor: torch.Tensor) -> dict:
        """Decode a tensor back to board state dictionary.
        
        Args:
            tensor: Tensor of shape (C, 8, 8)
        
        Returns:
            Board state dictionary
        """
        # Ensure tensor is on CPU for indexing
        tensor = tensor.cpu()
        
        # Reverse mapping
        channel_to_piece = {v: k for k, v in self.PIECE_CHANNELS.items()}
        
        # Decode pieces
        pieces = [[None] * 8 for _ in range(8)]
        for row in range(8):
            for col in range(8):
                for channel in range(self.NUM_PIECE_CHANNELS):
                    if tensor[channel, row, col] > 0.5:
                        pieces[row][col] = channel_to_piece[channel]
                        break
        
        board_state = {'pieces': pieces}
        
        # Decode metadata if present
        if tensor.shape[0] >= self.TOTAL_CHANNELS:
            board_state['turn'] = 'white' if tensor[12, 0, 0] > 0.5 else 'black'
            
            board_state['castling'] = {
                'K': tensor[13, 0, 0] > 0.5,
                'Q': tensor[14, 0, 0] > 0.5,
                'k': tensor[15, 0, 0] > 0.5,
                'q': tensor[16, 0, 0] > 0.5
            }
            
            en_passant_mask = tensor[17] > 0.5
            if en_passant_mask.any():
                indices = torch.where(en_passant_mask)
                board_state['en_passant'] = (int(indices[0][0]), int(indices[1][0]))
            else:
                board_state['en_passant'] = None
        
        return board_state
    
    def encode_fen(self, fen: str) -> torch.Tensor:
        """Encode a FEN string to tensor.
        
        Args:
            fen: FEN string representation of chess position
        
        Returns:
            Tensor of shape (C, 8, 8)
        """
        board_state = self._parse_fen(fen)
        return self.encode(board_state)
    
    def _parse_fen(self, fen: str) -> dict:
        """Parse FEN string to board state dictionary."""
        parts = fen.split()
        
        # Parse piece placement
        pieces = [[None] * 8 for _ in range(8)]
        rows = parts[0].split('/')
        
        for row_idx, row in enumerate(rows):
            col_idx = 0
            for char in row:
                if char.isdigit():
                    col_idx += int(char)
                else:
                    pieces[row_idx][col_idx] = char
                    col_idx += 1
        
        board_state = {'pieces': pieces}
        
        # Parse turn
        if len(parts) > 1:
            board_state['turn'] = 'white' if parts[1] == 'w' else 'black'
        else:
            board_state['turn'] = 'white'
        
        # Parse castling
        castling = {'K': False, 'Q': False, 'k': False, 'q': False}
        if len(parts) > 2 and parts[2] != '-':
            for char in parts[2]:
                if char in castling:
                    castling[char] = True
        board_state['castling'] = castling
        
        # Parse en passant
        if len(parts) > 3 and parts[3] != '-':
            col = ord(parts[3][0]) - ord('a')
            row = 8 - int(parts[3][1])
            board_state['en_passant'] = (row, col)
        else:
            board_state['en_passant'] = None
        
        return board_state
    
    def get_attack_planes(
        self,
        tensor: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Extract attack plane tensors for white and black.
        
        Args:
            tensor: Encoded board tensor
        
        Returns:
            Tuple of (white_pieces, black_pieces) tensors
        """
        white_pieces = tensor[:6].sum(dim=0)
        black_pieces = tensor[6:12].sum(dim=0)
        return white_pieces, black_pieces

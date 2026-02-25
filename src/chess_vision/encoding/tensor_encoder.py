"""Tensor encoding for chess board states."""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any

from .piece_encoder import (
    PieceEncoder,
    SquareEncoder,
    default_piece_encoder,
    default_square_encoder,
    PIECE_VALUES,
    PIECE_MOBILITY
)


class ChessTensorEncoder:
    """Encodes chess board states into tensor representations for neural network input."""
    
    def __init__(
        self,
        include_attack_maps: bool = True,
        include_mobility: bool = True,
        include_material: bool = True,
        device: str = 'cpu'
    ):
        self.include_attack_maps = include_attack_maps
        self.include_mobility = include_mobility
        self.include_material = include_material
        self.device = device
        
        self.piece_encoder = PieceEncoder()
        self.square_encoder = SquareEncoder()
        
        # 12 piece planes + optional feature planes
        self.num_piece_planes = 12
        self.num_feature_planes = self._calculate_feature_planes()
        self.total_planes = self.num_piece_planes + self.num_feature_planes
    
    def _calculate_feature_planes(self) -> int:
        """Calculate number of additional feature planes."""
        planes = 0
        if self.include_attack_maps:
            planes += 2  # White and black attack maps
        if self.include_mobility:
            planes += 2  # White and black mobility
        if self.include_material:
            planes += 1  # Material balance
        # Additional planes for game state
        planes += 4  # Castling rights
        planes += 1  # Side to move
        planes += 1  # En passant
        return planes
    
    def encode_board(self, board_state: Dict[str, Any]) -> torch.Tensor:
        """Encode a board state dictionary into a tensor.
        
        Args:
            board_state: Dictionary containing:
                - pieces: Dict mapping squares to piece characters
                - turn: 'white' or 'black'
                - castling: Dict with 'K', 'Q', 'k', 'q' boolean rights
                - en_passant: Optional en passant target square
        
        Returns:
            Tensor of shape (total_planes, 8, 8)
        """
        tensor = torch.zeros(self.total_planes, 8, 8, device=self.device)
        
        pieces = board_state.get('pieces', {})
        turn = board_state.get('turn', 'white')
        castling = board_state.get('castling', {'K': True, 'Q': True, 'k': True, 'q': True})
        en_passant = board_state.get('en_passant', None)
        
        # Encode pieces on their respective planes
        plane_idx = 0
        for piece_char in ['P', 'N', 'B', 'R', 'Q', 'K', 'p', 'n', 'b', 'r', 'q', 'k']:
            for square, piece in pieces.items():
                if piece == piece_char:
                    row, col = self.square_encoder.square_to_coords(square)
                    tensor[plane_idx, row, col] = 1.0
            plane_idx += 1
        
        # Encode additional features
        if self.include_attack_maps:
            white_attacks, black_attacks = self._compute_attack_maps(pieces)
            tensor[plane_idx] = white_attacks
            tensor[plane_idx + 1] = black_attacks
            plane_idx += 2
        
        if self.include_mobility:
            white_mobility, black_mobility = self._compute_mobility_maps(pieces)
            tensor[plane_idx] = white_mobility
            tensor[plane_idx + 1] = black_mobility
            plane_idx += 2
        
        if self.include_material:
            material = self._compute_material_plane(pieces)
            tensor[plane_idx] = material
            plane_idx += 1
        
        # Castling rights (4 planes)
        if castling.get('K', False):
            tensor[plane_idx].fill_(1.0)
        plane_idx += 1
        if castling.get('Q', False):
            tensor[plane_idx].fill_(1.0)
        plane_idx += 1
        if castling.get('k', False):
            tensor[plane_idx].fill_(1.0)
        plane_idx += 1
        if castling.get('q', False):
            tensor[plane_idx].fill_(1.0)
        plane_idx += 1
        
        # Side to move
        if turn == 'white':
            tensor[plane_idx].fill_(1.0)
        plane_idx += 1
        
        # En passant target
        if en_passant:
            row, col = self.square_encoder.square_to_coords(en_passant)
            tensor[plane_idx, row, col] = 1.0
        
        return tensor
    
    def _compute_attack_maps(self, pieces: Dict[str, str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute attack maps for both sides."""
        white_attacks = torch.zeros(8, 8, device=self.device)
        black_attacks = torch.zeros(8, 8, device=self.device)
        
        for square, piece in pieces.items():
            row, col = self.square_encoder.square_to_coords(square)
            attacks = self._get_piece_attacks(piece, row, col, pieces)
            
            target_map = white_attacks if piece.isupper() else black_attacks
            for attack_row, attack_col in attacks:
                if 0 <= attack_row < 8 and 0 <= attack_col < 8:
                    target_map[attack_row, attack_col] += 1.0
        
        # Normalize
        white_attacks = torch.clamp(white_attacks / 5.0, 0, 1)
        black_attacks = torch.clamp(black_attacks / 5.0, 0, 1)
        
        return white_attacks, black_attacks
    
    def _compute_mobility_maps(self, pieces: Dict[str, str]) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute mobility influence maps."""
        white_mobility = torch.zeros(8, 8, device=self.device)
        black_mobility = torch.zeros(8, 8, device=self.device)
        
        for square, piece in pieces.items():
            row, col = self.square_encoder.square_to_coords(square)
            mobility_value = PIECE_MOBILITY.get(piece, 0.0) / 27.0  # Normalize by queen mobility
            
            target_map = white_mobility if piece.isupper() else black_mobility
            target_map[row, col] = mobility_value
        
        return white_mobility, black_mobility
    
    def _compute_material_plane(self, pieces: Dict[str, str]) -> torch.Tensor:
        """Compute material balance plane."""
        material_balance = 0.0
        for piece in pieces.values():
            material_balance += PIECE_VALUES.get(piece, 0.0)
        
        # Normalize to [-1, 1] range
        normalized = max(-1.0, min(1.0, material_balance / 20.0))
        
        material_plane = torch.full((8, 8), normalized, device=self.device)
        return material_plane
    
    def _get_piece_attacks(self, piece: str, row: int, col: int, pieces: Dict[str, str]) -> List[Tuple[int, int]]:
        """Get list of squares attacked by a piece."""
        attacks = []
        piece_type = piece.upper()
        
        if piece_type == 'P':
            direction = 1 if piece.isupper() else -1
            attacks.extend([
                (row + direction, col - 1),
                (row + direction, col + 1)
            ])
        
        elif piece_type == 'N':
            knight_moves = [
                (-2, -1), (-2, 1), (-1, -2), (-1, 2),
                (1, -2), (1, 2), (2, -1), (2, 1)
            ]
            for dr, dc in knight_moves:
                attacks.append((row + dr, col + dc))
        
        elif piece_type == 'K':
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr != 0 or dc != 0:
                        attacks.append((row + dr, col + dc))
        
        elif piece_type in ['B', 'Q']:
            for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                attacks.extend(self._ray_attacks(row, col, dr, dc, pieces))
        
        if piece_type in ['R', 'Q']:
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                attacks.extend(self._ray_attacks(row, col, dr, dc, pieces))
        
        return [(r, c) for r, c in attacks if 0 <= r < 8 and 0 <= c < 8]
    
    def _ray_attacks(self, row: int, col: int, dr: int, dc: int, pieces: Dict[str, str]) -> List[Tuple[int, int]]:
        """Get attacks along a ray direction."""
        attacks = []
        r, c = row + dr, col + dc
        
        while 0 <= r < 8 and 0 <= c < 8:
            attacks.append((r, c))
            square = self.square_encoder.coords_to_square(r, c)
            if square in pieces:
                break
            r += dr
            c += dc
        
        return attacks
    
    def encode_batch(self, board_states: List[Dict[str, Any]]) -> torch.Tensor:
        """Encode a batch of board states.
        
        Returns:
            Tensor of shape (batch_size, total_planes, 8, 8)
        """
        tensors = [self.encode_board(state) for state in board_states]
        return torch.stack(tensors)
    
    def get_input_channels(self) -> int:
        """Return the number of input channels for the neural network."""
        return self.total_planes

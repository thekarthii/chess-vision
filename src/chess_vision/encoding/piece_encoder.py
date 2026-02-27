"""Piece encoding utilities for chess board representation."""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple


PIECE_TO_INDEX = {
    'P': 0, 'N': 1, 'B': 2, 'R': 3, 'Q': 4, 'K': 5,
    'p': 6, 'n': 7, 'b': 8, 'r': 9, 'q': 10, 'k': 11
}

INDEX_TO_PIECE = {v: k for k, v in PIECE_TO_INDEX.items()}

NUM_PIECE_TYPES = 12


class PieceEncoder:
    """Encodes chess pieces into tensor representations."""
    
    def __init__(self, embedding_dim: int = 64):
        """Initialize piece encoder.
        
        Args:
            embedding_dim: Dimension of piece embeddings
        """
        self.embedding_dim = embedding_dim
        self.num_pieces = NUM_PIECE_TYPES
        self._embedding_matrix: Optional[torch.Tensor] = None
    
    @property
    def embedding_matrix(self) -> torch.Tensor:
        """Lazy initialization of embedding matrix."""
        if self._embedding_matrix is None:
            self._embedding_matrix = self._create_embedding_matrix()
        return self._embedding_matrix
    
    def _create_embedding_matrix(self) -> torch.Tensor:
        """Create learnable embedding matrix for pieces."""
        matrix = torch.randn(self.num_pieces + 1, self.embedding_dim)
        matrix[-1] = 0  # Empty square embedding
        return matrix
    
    def encode_piece(self, piece: Optional[str]) -> torch.Tensor:
        """Encode a single piece to one-hot representation.
        
        Args:
            piece: Piece character or None for empty square
            
        Returns:
            One-hot tensor of shape (NUM_PIECE_TYPES + 1,)
        """
        one_hot = torch.zeros(self.num_pieces + 1)
        
        if piece is None or piece == '.':
            one_hot[-1] = 1.0
        elif piece in PIECE_TO_INDEX:
            one_hot[PIECE_TO_INDEX[piece]] = 1.0
        else:
            one_hot[-1] = 1.0
        
        return one_hot
    
    def encode_board(self, board_state: List[List[Optional[str]]]) -> torch.Tensor:
        """Encode entire board to tensor representation.
        
        Args:
            board_state: 8x8 list of piece characters
            
        Returns:
            Tensor of shape (NUM_PIECE_TYPES + 1, 8, 8)
        """
        encoded = torch.zeros(self.num_pieces + 1, 8, 8)
        
        for rank in range(8):
            for file in range(8):
                piece = board_state[rank][file]
                if piece is None or piece == '.':
                    encoded[-1, rank, file] = 1.0
                elif piece in PIECE_TO_INDEX:
                    encoded[PIECE_TO_INDEX[piece], rank, file] = 1.0
                else:
                    encoded[-1, rank, file] = 1.0
        
        return encoded
    
    def encode_board_batch(
        self, 
        board_states: List[List[List[Optional[str]]]]
    ) -> torch.Tensor:
        """Encode batch of boards to tensor representation.
        
        Args:
            board_states: List of 8x8 board states
            
        Returns:
            Tensor of shape (batch_size, NUM_PIECE_TYPES + 1, 8, 8)
        """
        batch_size = len(board_states)
        # Fixed: Properly initialize batch tensor with correct dimensions
        encoded = torch.zeros(batch_size, self.num_pieces + 1, 8, 8)
        
        for batch_idx, board_state in enumerate(board_states):
            for rank in range(8):
                for file in range(8):
                    piece = board_state[rank][file]
                    if piece is None or piece == '.':
                        encoded[batch_idx, -1, rank, file] = 1.0
                    elif piece in PIECE_TO_INDEX:
                        encoded[batch_idx, PIECE_TO_INDEX[piece], rank, file] = 1.0
                    else:
                        encoded[batch_idx, -1, rank, file] = 1.0
        
        return encoded
    
    def get_piece_embedding(self, piece: Optional[str]) -> torch.Tensor:
        """Get embedding vector for a piece.
        
        Args:
            piece: Piece character or None for empty square
            
        Returns:
            Embedding tensor of shape (embedding_dim,)
        """
        if piece is None or piece == '.':
            idx = self.num_pieces
        elif piece in PIECE_TO_INDEX:
            idx = PIECE_TO_INDEX[piece]
        else:
            idx = self.num_pieces
        
        return self.embedding_matrix[idx]
    
    def get_board_embeddings(self, board_state: List[List[Optional[str]]]) -> torch.Tensor:
        """Get embeddings for entire board.
        
        Args:
            board_state: 8x8 list of piece characters
            
        Returns:
            Tensor of shape (8, 8, embedding_dim)
        """
        embeddings = torch.zeros(8, 8, self.embedding_dim)
        
        for rank in range(8):
            for file in range(8):
                piece = board_state[rank][file]
                embeddings[rank, file] = self.get_piece_embedding(piece)
        
        return embeddings
    
    def get_board_embeddings_batch(
        self, 
        board_states: List[List[List[Optional[str]]]]
    ) -> torch.Tensor:
        """Get embeddings for batch of boards.
        
        Args:
            board_states: List of 8x8 board states
            
        Returns:
            Tensor of shape (batch_size, 8, 8, embedding_dim)
        """
        batch_size = len(board_states)
        # Fixed: Ensure consistent batch dimension ordering
        embeddings = torch.zeros(batch_size, 8, 8, self.embedding_dim)
        
        for batch_idx, board_state in enumerate(board_states):
            embeddings[batch_idx] = self.get_board_embeddings(board_state)
        
        return embeddings
    
    def decode_one_hot(self, one_hot: torch.Tensor) -> Optional[str]:
        """Decode one-hot tensor back to piece character.
        
        Args:
            one_hot: One-hot tensor of shape (NUM_PIECE_TYPES + 1,)
            
        Returns:
            Piece character or None for empty square
        """
        idx = torch.argmax(one_hot).item()
        
        if idx == self.num_pieces:
            return None
        
        return INDEX_TO_PIECE.get(idx)
    
    def decode_board(self, encoded: torch.Tensor) -> List[List[Optional[str]]]:
        """Decode encoded board tensor back to board state.
        
        Args:
            encoded: Tensor of shape (NUM_PIECE_TYPES + 1, 8, 8) or
                     (batch_size, NUM_PIECE_TYPES + 1, 8, 8)
            
        Returns:
            8x8 list of piece characters (or list of boards if batched)
        """
        # Handle batch dimension
        if encoded.dim() == 4:
            return [self.decode_board(encoded[i]) for i in range(encoded.shape[0])]
        
        board = []
        
        for rank in range(8):
            row = []
            for file in range(8):
                one_hot = encoded[:, rank, file]
                piece = self.decode_one_hot(one_hot)
                row.append(piece)
            board.append(row)
        
        return board


def get_piece_value(piece: Optional[str]) -> float:
    """Get material value of a piece.
    
    Args:
        piece: Piece character or None
        
    Returns:
        Material value (positive for white, negative for black)
    """
    values = {
        'P': 1.0, 'N': 3.0, 'B': 3.0, 'R': 5.0, 'Q': 9.0, 'K': 0.0,
        'p': -1.0, 'n': -3.0, 'b': -3.0, 'r': -5.0, 'q': -9.0, 'k': 0.0
    }
    return values.get(piece, 0.0)


def is_white_piece(piece: Optional[str]) -> bool:
    """Check if piece is white."""
    if piece is None:
        return False
    return piece.isupper()


def is_black_piece(piece: Optional[str]) -> bool:
    """Check if piece is black."""
    if piece is None:
        return False
    return piece.islower()

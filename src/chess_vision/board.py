"""Chess board representation and encoding utilities for neural network input."""

import numpy as np
from typing import Optional, List, Tuple
from dataclasses import dataclass
from enum import IntEnum


class PieceType(IntEnum):
    """Chess piece types with integer encoding."""
    EMPTY = 0
    PAWN = 1
    KNIGHT = 2
    BISHOP = 3
    ROOK = 4
    QUEEN = 5
    KING = 6


class Color(IntEnum):
    """Chess piece colors."""
    WHITE = 0
    BLACK = 1


@dataclass
class Piece:
    """Represents a chess piece."""
    piece_type: PieceType
    color: Color
    
    def __str__(self) -> str:
        symbols = {
            (PieceType.PAWN, Color.WHITE): 'P',
            (PieceType.KNIGHT, Color.WHITE): 'N',
            (PieceType.BISHOP, Color.WHITE): 'B',
            (PieceType.ROOK, Color.WHITE): 'R',
            (PieceType.QUEEN, Color.WHITE): 'Q',
            (PieceType.KING, Color.WHITE): 'K',
            (PieceType.PAWN, Color.BLACK): 'p',
            (PieceType.KNIGHT, Color.BLACK): 'n',
            (PieceType.BISHOP, Color.BLACK): 'b',
            (PieceType.ROOK, Color.BLACK): 'r',
            (PieceType.QUEEN, Color.BLACK): 'q',
            (PieceType.KING, Color.BLACK): 'k',
        }
        return symbols.get((self.piece_type, self.color), '.')


class BoardEncoder:
    """Encodes chess board positions for neural network input.
    
    Uses a 12-plane representation (6 piece types x 2 colors) plus
    additional planes for castling rights, en passant, and turn.
    """
    
    NUM_PIECE_PLANES = 12  # 6 piece types x 2 colors
    NUM_EXTRA_PLANES = 5   # castling (4) + turn (1)
    TOTAL_PLANES = NUM_PIECE_PLANES + NUM_EXTRA_PLANES
    BOARD_SIZE = 8
    
    def __init__(self):
        self._piece_to_plane = self._build_piece_plane_mapping()
    
    def _build_piece_plane_mapping(self) -> dict:
        """Create mapping from (piece_type, color) to plane index."""
        mapping = {}
        for color in Color:
            for piece_type in PieceType:
                if piece_type == PieceType.EMPTY:
                    continue
                plane_idx = color * 6 + (piece_type - 1)
                mapping[(piece_type, color)] = plane_idx
        return mapping
    
    def encode_board(self, board: 'ChessBoard') -> np.ndarray:
        """Encode a chess board position as a tensor.
        
        Args:
            board: ChessBoard instance to encode
            
        Returns:
            numpy array of shape (17, 8, 8) representing the position
        """
        tensor = np.zeros((self.TOTAL_PLANES, self.BOARD_SIZE, self.BOARD_SIZE), 
                         dtype=np.float32)
        
        # Encode pieces
        for rank in range(8):
            for file in range(8):
                piece = board.get_piece(rank, file)
                if piece is not None:
                    plane_idx = self._piece_to_plane[(piece.piece_type, piece.color)]
                    tensor[plane_idx, rank, file] = 1.0
        
        # Encode castling rights (planes 12-15)
        if board.can_castle_kingside(Color.WHITE):
            tensor[12, :, :] = 1.0
        if board.can_castle_queenside(Color.WHITE):
            tensor[13, :, :] = 1.0
        if board.can_castle_kingside(Color.BLACK):
            tensor[14, :, :] = 1.0
        if board.can_castle_queenside(Color.BLACK):
            tensor[15, :, :] = 1.0
        
        # Encode turn (plane 16)
        if board.turn == Color.WHITE:
            tensor[16, :, :] = 1.0
        
        return tensor
    
    def decode_move_index(self, index: int) -> Tuple[int, int, int, int]:
        """Decode a move index back to (from_rank, from_file, to_rank, to_file)."""
        to_file = index % 8
        index //= 8
        to_rank = index % 8
        index //= 8
        from_file = index % 8
        from_rank = index // 8
        return from_rank, from_file, to_rank, to_file


class ChessBoard:
    """Represents a chess board position."""
    
    def __init__(self):
        self._board: List[List[Optional[Piece]]] = [[None] * 8 for _ in range(8)]
        self.turn: Color = Color.WHITE
        self._castling_rights = {
            (Color.WHITE, 'kingside'): True,
            (Color.WHITE, 'queenside'): True,
            (Color.BLACK, 'kingside'): True,
            (Color.BLACK, 'queenside'): True,
        }
        self._en_passant_square: Optional[Tuple[int, int]] = None
        self._setup_initial_position()
    
    def _setup_initial_position(self):
        """Set up the standard chess starting position."""
        # White pieces
        back_rank_white = [PieceType.ROOK, PieceType.KNIGHT, PieceType.BISHOP, 
                          PieceType.QUEEN, PieceType.KING, PieceType.BISHOP,
                          PieceType.KNIGHT, PieceType.ROOK]
        for file, piece_type in enumerate(back_rank_white):
            self._board[0][file] = Piece(piece_type, Color.WHITE)
            self._board[1][file] = Piece(PieceType.PAWN, Color.WHITE)
        
        # Black pieces
        back_rank_black = back_rank_white
        for file, piece_type in enumerate(back_rank_black):
            self._board[7][file] = Piece(piece_type, Color.BLACK)
            self._board[6][file] = Piece(PieceType.PAWN, Color.BLACK)
    
    def get_piece(self, rank: int, file: int) -> Optional[Piece]:
        """Get the piece at a given square."""
        if not (0 <= rank < 8 and 0 <= file < 8):
            return None
        return self._board[rank][file]
    
    def set_piece(self, rank: int, file: int, piece: Optional[Piece]):
        """Set a piece at a given square."""
        if 0 <= rank < 8 and 0 <= file < 8:
            self._board[rank][file] = piece
    
    def can_castle_kingside(self, color: Color) -> bool:
        """Check if kingside castling is available."""
        return self._castling_rights[(color, 'kingside')]
    
    def can_castle_queenside(self, color: Color) -> bool:
        """Check if queenside castling is available."""
        return self._castling_rights[(color, 'queenside')]
    
    def clear(self):
        """Clear the board."""
        self._board = [[None] * 8 for _ in range(8)]
    
    @classmethod
    def from_fen(cls, fen: str) -> 'ChessBoard':
        """Create a board from a FEN string."""
        board = cls()
        board.clear()
        
        parts = fen.split()
        position = parts[0]
        
        piece_map = {
            'P': (PieceType.PAWN, Color.WHITE),
            'N': (PieceType.KNIGHT, Color.WHITE),
            'B': (PieceType.BISHOP, Color.WHITE),
            'R': (PieceType.ROOK, Color.WHITE),
            'Q': (PieceType.QUEEN, Color.WHITE),
            'K': (PieceType.KING, Color.WHITE),
            'p': (PieceType.PAWN, Color.BLACK),
            'n': (PieceType.KNIGHT, Color.BLACK),
            'b': (PieceType.BISHOP, Color.BLACK),
            'r': (PieceType.ROOK, Color.BLACK),
            'q': (PieceType.QUEEN, Color.BLACK),
            'k': (PieceType.KING, Color.BLACK),
        }
        
        rank = 7
        file = 0
        
        for char in position:
            if char == '/':
                rank -= 1
                file = 0
            elif char.isdigit():
                file += int(char)
            else:
                piece_type, color = piece_map[char]
                board.set_piece(rank, file, Piece(piece_type, color))
                file += 1
        
        # Parse turn
        if len(parts) > 1:
            board.turn = Color.WHITE if parts[1] == 'w' else Color.BLACK
        
        # Parse castling rights
        if len(parts) > 2:
            castling = parts[2]
            board._castling_rights = {
                (Color.WHITE, 'kingside'): 'K' in castling,
                (Color.WHITE, 'queenside'): 'Q' in castling,
                (Color.BLACK, 'kingside'): 'k' in castling,
                (Color.BLACK, 'queenside'): 'q' in castling,
            }
        
        return board
    
    def __str__(self) -> str:
        """Return a string representation of the board."""
        lines = []
        for rank in range(7, -1, -1):
            row = []
            for file in range(8):
                piece = self._board[rank][file]
                row.append(str(piece) if piece else '.')
            lines.append(' '.join(row))
        return '\n'.join(lines)

"""Tests for chess board representation and encoding."""

import pytest
import numpy as np

from chess_vision.board import (
    ChessBoard, 
    BoardEncoder, 
    Piece, 
    PieceType, 
    Color
)


class TestChessBoard:
    """Tests for ChessBoard class."""
    
    def test_initial_position(self):
        """Test that initial position is set up correctly."""
        board = ChessBoard()
        
        # Check white pieces
        assert board.get_piece(0, 0).piece_type == PieceType.ROOK
        assert board.get_piece(0, 4).piece_type == PieceType.KING
        assert board.get_piece(1, 0).piece_type == PieceType.PAWN
        
        # Check black pieces
        assert board.get_piece(7, 0).piece_type == PieceType.ROOK
        assert board.get_piece(7, 4).piece_type == PieceType.KING
        assert board.get_piece(6, 0).piece_type == PieceType.PAWN
        
        # Check empty squares
        assert board.get_piece(4, 4) is None
    
    def test_from_fen_starting_position(self):
        """Test FEN parsing for starting position."""
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        board = ChessBoard.from_fen(fen)
        
        assert board.turn == Color.WHITE
        assert board.can_castle_kingside(Color.WHITE)
        assert board.can_castle_queenside(Color.WHITE)
        assert board.get_piece(0, 4).piece_type == PieceType.KING
    
    def test_from_fen_custom_position(self):
        """Test FEN parsing for a custom position."""
        fen = "r1bqkb1r/pppp1ppp/2n2n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
        board = ChessBoard.from_fen(fen)
        
        # Knight on f3
        piece = board.get_piece(2, 5)
        assert piece is not None
        assert piece.piece_type == PieceType.KNIGHT
        assert piece.color == Color.WHITE
        
        # Pawn on e4
        piece = board.get_piece(3, 4)
        assert piece is not None
        assert piece.piece_type == PieceType.PAWN
    
    def test_set_and_get_piece(self):
        """Test setting and getting pieces."""
        board = ChessBoard()
        board.clear()
        
        piece = Piece(PieceType.QUEEN, Color.WHITE)
        board.set_piece(4, 4, piece)
        
        retrieved = board.get_piece(4, 4)
        assert retrieved is not None
        assert retrieved.piece_type == PieceType.QUEEN
        assert retrieved.color == Color.WHITE


class TestBoardEncoder:
    """Tests for BoardEncoder class."""
    
    def test_encode_shape(self):
        """Test that encoded board has correct shape."""
        board = ChessBoard()
        encoder = BoardEncoder()
        
        tensor = encoder.encode_board(board)
        
        assert tensor.shape == (17, 8, 8)
        assert tensor.dtype == np.float32
    
    def test_encode_initial_position(self):
        """Test encoding of initial position."""
        board = ChessBoard()
        encoder = BoardEncoder()
        
        tensor = encoder.encode_board(board)
        
        # White pawns should be on rank 1 (index 1)
        white_pawn_plane = tensor[0]  # Plane 0: white pawns
        assert white_pawn_plane[1, :].sum() == 8  # 8 pawns
        
        # All castling rights should be set
        assert tensor[12, 0, 0] == 1.0  # White kingside
        assert tensor[13, 0, 0] == 1.0  # White queenside
        
        # White to move
        assert tensor[16, 0, 0] == 1.0
    
    def test_decode_move_index(self):
        """Test move index decoding."""
        encoder = BoardEncoder()
        
        # Test e2-e4: from (1, 4) to (3, 4)
        # Index = from_rank * 512 + from_file * 64 + to_rank * 8 + to_file
        index = 1 * 512 + 4 * 64 + 3 * 8 + 4
        
        from_rank, from_file, to_rank, to_file = encoder.decode_move_index(index)
        
        assert from_rank == 1
        assert from_file == 4
        assert to_rank == 3
        assert to_file == 4


class TestPiece:
    """Tests for Piece class."""
    
    def test_piece_string_representation(self):
        """Test piece string representation."""
        white_king = Piece(PieceType.KING, Color.WHITE)
        black_queen = Piece(PieceType.QUEEN, Color.BLACK)
        
        assert str(white_king) == 'K'
        assert str(black_queen) == 'q'

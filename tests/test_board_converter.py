"""Tests for the BoardConverter class."""

import pytest
import torch
import chess

from chess_vision.encoding.board_converter import BoardConverter


class TestBoardConverter:
    """Test suite for BoardConverter."""
    
    @pytest.fixture
    def converter(self):
        """Create a default converter."""
        return BoardConverter()
    
    @pytest.fixture
    def minimal_converter(self):
        """Create a converter with minimal channels."""
        return BoardConverter(
            include_attack_maps=False,
            include_move_count=False
        )
    
    def test_initial_position_shape(self, converter):
        """Test tensor shape for initial position."""
        board = chess.Board()
        tensor = converter.board_to_tensor(board)
        
        assert tensor.shape == (converter.num_channels, 8, 8)
    
    def test_minimal_channels(self, minimal_converter):
        """Test minimal channel configuration."""
        board = chess.Board()
        tensor = minimal_converter.board_to_tensor(board)
        
        # 12 piece channels + 4 special channels
        expected_channels = 16
        assert tensor.shape[0] == expected_channels
    
    def test_piece_encoding_initial(self, converter):
        """Test piece encoding for initial position."""
        board = chess.Board()
        tensor = converter.board_to_tensor(board)
        
        # White pawns on rank 2 (index 1)
        white_pawns = tensor[0]  # First channel is white pawns
        assert white_pawns[1, :].sum() == 8  # 8 pawns on rank 2
        
        # Black pawns on rank 7 (index 6)
        black_pawns = tensor[6]  # 7th channel is black pawns
        assert black_pawns[6, :].sum() == 8  # 8 pawns on rank 7
    
    def test_empty_board(self, converter):
        """Test encoding of empty board."""
        board = chess.Board(fen="8/8/8/8/8/8/8/8 w - - 0 1")
        tensor = converter.board_to_tensor(board)
        
        # Piece channels should be all zeros
        piece_tensor = tensor[:12]
        assert piece_tensor.sum() == 0
    
    def test_castling_rights_encoding(self, converter):
        """Test castling rights encoding."""
        # Full castling rights
        board_full = chess.Board()
        tensor_full = converter.board_to_tensor(board_full)
        
        # No castling rights
        board_none = chess.Board(fen="r3k2r/8/8/8/8/8/8/R3K2R w - - 0 1")
        tensor_none = converter.board_to_tensor(board_none)
        
        channel_info = converter.get_channel_info()
        special_start = channel_info['special'][0]
        
        # Castling channels should differ
        assert tensor_full[special_start].sum() != tensor_none[special_start].sum()
    
    def test_en_passant_encoding(self, converter):
        """Test en passant square encoding."""
        # Position with en passant available
        board = chess.Board(fen="rnbqkbnr/pppp1ppp/8/4pP2/8/8/PPPPP1PP/RNBQKBNR w KQkq e6 0 3")
        tensor = converter.board_to_tensor(board)
        
        channel_info = converter.get_channel_info()
        special_start = channel_info['special'][0]
        ep_channel = tensor[special_start + 2]
        
        # e6 square should be marked (row 5, col 4)
        assert ep_channel[5, 4] == 1.0
        assert ep_channel.sum() == 1.0  # Only one square marked
    
    def test_side_to_move(self, converter):
        """Test side to move encoding."""
        board_white = chess.Board()
        board_black = chess.Board()
        board_black.push(chess.Move.from_uci("e2e4"))
        
        tensor_white = converter.board_to_tensor(board_white)
        tensor_black = converter.board_to_tensor(board_black)
        
        channel_info = converter.get_channel_info()
        special_start = channel_info['special'][0]
        turn_channel_idx = special_start + 3
        
        # White to move - channel should be 1
        assert tensor_white[turn_channel_idx].mean() == 1.0
        
        # Black to move - channel should be 0
        assert tensor_black[turn_channel_idx].mean() == 0.0
    
    def test_batch_convert(self, converter):
        """Test batch conversion."""
        boards = [
            chess.Board(),
            chess.Board(fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1"),
            chess.Board(fen="r1bqkbnr/pppppppp/2n5/8/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 1 2"),
        ]
        
        batch = converter.batch_convert(boards)
        
        assert batch.shape == (3, converter.num_channels, 8, 8)
    
    def test_device_placement(self):
        """Test tensor device placement."""
        device = torch.device('cpu')
        converter = BoardConverter(device=device)
        
        board = chess.Board()
        tensor = converter.board_to_tensor(board)
        
        assert tensor.device == device
    
    def test_attack_maps(self, converter):
        """Test attack map encoding."""
        board = chess.Board()
        tensor = converter.board_to_tensor(board)
        
        channel_info = converter.get_channel_info()
        attack_start = channel_info['attacks'][0]
        
        white_attacks = tensor[attack_start]
        black_attacks = tensor[attack_start + 1]
        
        # Initial position should have some attacks
        assert white_attacks.sum() > 0
        assert black_attacks.sum() > 0
    
    def test_channel_info_consistency(self, converter):
        """Test channel info matches actual tensor."""
        board = chess.Board()
        tensor = converter.board_to_tensor(board)
        
        channel_info = converter.get_channel_info()
        
        total_channels = 0
        for name, (start, end) in channel_info.items():
            total_channels = max(total_channels, end)
        
        assert total_channels == converter.num_channels
        assert tensor.shape[0] == converter.num_channels

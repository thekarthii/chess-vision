"""Tests for tensor encoder module."""

import pytest
import torch

from chess_vision.encoding import TensorEncoder, BoardEncoder


class TestTensorEncoder:
    """Test cases for TensorEncoder."""
    
    @pytest.fixture
    def encoder(self):
        """Create encoder instance."""
        return TensorEncoder()
    
    @pytest.fixture
    def starting_position(self):
        """Create starting position board state."""
        pieces = [
            ['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
            ['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
            [None] * 8,
            [None] * 8,
            [None] * 8,
            [None] * 8,
            ['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
            ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
        ]
        return {
            'pieces': pieces,
            'turn': 'white',
            'castling': {'K': True, 'Q': True, 'k': True, 'q': True},
            'en_passant': None
        }
    
    def test_encoder_is_board_encoder(self, encoder):
        """Test that TensorEncoder inherits from BoardEncoder."""
        assert isinstance(encoder, BoardEncoder)
    
    def test_num_channels_with_meta(self, encoder):
        """Test channel count with metadata."""
        assert encoder.num_channels == 18
    
    def test_num_channels_without_meta(self):
        """Test channel count without metadata."""
        encoder = TensorEncoder(include_meta=False)
        assert encoder.num_channels == 12
    
    def test_encode_shape(self, encoder, starting_position):
        """Test encoded tensor shape."""
        tensor = encoder.encode(starting_position)
        assert tensor.shape == (18, 8, 8)
    
    def test_encode_dtype(self, encoder, starting_position):
        """Test encoded tensor dtype."""
        tensor = encoder.encode(starting_position)
        assert tensor.dtype == torch.float32
    
    def test_encode_pieces(self, encoder, starting_position):
        """Test piece encoding."""
        tensor = encoder.encode(starting_position)
        
        # White pawns on rank 6 (index 6)
        assert tensor[0, 6, :].sum() == 8  # 8 white pawns
        
        # Black pawns on rank 1 (index 1)
        assert tensor[6, 1, :].sum() == 8  # 8 black pawns
    
    def test_encode_turn(self, encoder, starting_position):
        """Test turn encoding."""
        tensor = encoder.encode(starting_position)
        assert tensor[12, 0, 0] == 1.0  # White's turn
        
        starting_position['turn'] = 'black'
        tensor = encoder.encode(starting_position)
        assert tensor[12, 0, 0] == 0.0  # Black's turn
    
    def test_encode_castling(self, encoder, starting_position):
        """Test castling rights encoding."""
        tensor = encoder.encode(starting_position)
        assert tensor[13, 0, 0] == 1.0  # K
        assert tensor[14, 0, 0] == 1.0  # Q
        assert tensor[15, 0, 0] == 1.0  # k
        assert tensor[16, 0, 0] == 1.0  # q
    
    def test_encode_en_passant(self, encoder, starting_position):
        """Test en passant encoding."""
        starting_position['en_passant'] = (2, 4)  # e6
        tensor = encoder.encode(starting_position)
        assert tensor[17, 2, 4] == 1.0
    
    def test_decode_roundtrip(self, encoder, starting_position):
        """Test encode-decode roundtrip."""
        tensor = encoder.encode(starting_position)
        decoded = encoder.decode(tensor)
        
        assert decoded['turn'] == starting_position['turn']
        assert decoded['castling'] == starting_position['castling']
        assert decoded['en_passant'] == starting_position['en_passant']
    
    def test_encode_batch(self, encoder, starting_position):
        """Test batch encoding."""
        batch = [starting_position, starting_position, starting_position]
        tensor = encoder.encode_batch(batch)
        assert tensor.shape == (3, 18, 8, 8)
    
    def test_encode_fen_starting(self, encoder):
        """Test FEN encoding for starting position."""
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        tensor = encoder.encode_fen(fen)
        assert tensor.shape == (18, 8, 8)
        
        # Check white king on e1
        assert tensor[5, 7, 4] == 1.0
        
        # Check black king on e8
        assert tensor[11, 0, 4] == 1.0
    
    def test_encode_fen_with_en_passant(self, encoder):
        """Test FEN encoding with en passant."""
        fen = "rnbqkbnr/pppp1ppp/8/4pP2/8/8/PPPPP1PP/RNBQKBNR w KQkq e6 0 3"
        tensor = encoder.encode_fen(fen)
        
        # En passant on e6 (row 2, col 4)
        assert tensor[17, 2, 4] == 1.0
    
    def test_get_attack_planes(self, encoder, starting_position):
        """Test attack plane extraction."""
        tensor = encoder.encode(starting_position)
        white_pieces, black_pieces = encoder.get_attack_planes(tensor)
        
        assert white_pieces.shape == (8, 8)
        assert black_pieces.shape == (8, 8)
        
        # 16 white pieces, 16 black pieces
        assert white_pieces.sum() == 16
        assert black_pieces.sum() == 16
    
    def test_device_placement(self):
        """Test tensor device placement."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
        
        encoder = TensorEncoder(device=torch.device('cuda'))
        board_state = {
            'pieces': [[None] * 8 for _ in range(8)],
            'turn': 'white',
            'castling': {},
            'en_passant': None
        }
        tensor = encoder.encode(board_state)
        assert tensor.device.type == 'cuda'

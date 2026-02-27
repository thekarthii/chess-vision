"""Tests for piece encoder module."""

import pytest
import torch

from chess_vision.encoding.piece_encoder import (
    PieceEncoder,
    PIECE_TO_INDEX,
    NUM_PIECE_TYPES,
    get_piece_value,
    is_white_piece,
    is_black_piece
)


class TestPieceEncoder:
    """Tests for PieceEncoder class."""
    
    @pytest.fixture
    def encoder(self):
        return PieceEncoder(embedding_dim=32)
    
    @pytest.fixture
    def sample_board(self):
        """Starting position board."""
        return [
            ['r', 'n', 'b', 'q', 'k', 'b', 'n', 'r'],
            ['p', 'p', 'p', 'p', 'p', 'p', 'p', 'p'],
            [None, None, None, None, None, None, None, None],
            [None, None, None, None, None, None, None, None],
            [None, None, None, None, None, None, None, None],
            [None, None, None, None, None, None, None, None],
            ['P', 'P', 'P', 'P', 'P', 'P', 'P', 'P'],
            ['R', 'N', 'B', 'Q', 'K', 'B', 'N', 'R']
        ]
    
    def test_encode_piece_white_pawn(self, encoder):
        one_hot = encoder.encode_piece('P')
        assert one_hot.shape == (NUM_PIECE_TYPES + 1,)
        assert one_hot[PIECE_TO_INDEX['P']] == 1.0
        assert one_hot.sum() == 1.0
    
    def test_encode_piece_empty(self, encoder):
        one_hot = encoder.encode_piece(None)
        assert one_hot.shape == (NUM_PIECE_TYPES + 1,)
        assert one_hot[-1] == 1.0
        assert one_hot.sum() == 1.0
    
    def test_encode_board_shape(self, encoder, sample_board):
        encoded = encoder.encode_board(sample_board)
        assert encoded.shape == (NUM_PIECE_TYPES + 1, 8, 8)
    
    def test_encode_board_batch_shape(self, encoder, sample_board):
        """Test that batch encoding produces correct tensor dimensions."""
        batch = [sample_board, sample_board, sample_board]
        encoded = encoder.encode_board_batch(batch)
        
        # This was the bug: dimensions were incorrect
        assert encoded.shape == (3, NUM_PIECE_TYPES + 1, 8, 8)
        assert encoded.dim() == 4
    
    def test_encode_board_batch_values(self, encoder, sample_board):
        """Test that batch encoding preserves values correctly."""
        single_encoded = encoder.encode_board(sample_board)
        batch_encoded = encoder.encode_board_batch([sample_board])
        
        # Single encoded should match first element of batch
        assert torch.allclose(single_encoded, batch_encoded[0])
    
    def test_get_board_embeddings_shape(self, encoder, sample_board):
        embeddings = encoder.get_board_embeddings(sample_board)
        assert embeddings.shape == (8, 8, 32)
    
    def test_get_board_embeddings_batch_shape(self, encoder, sample_board):
        """Test batch embedding dimensions."""
        batch = [sample_board, sample_board]
        embeddings = encoder.get_board_embeddings_batch(batch)
        
        assert embeddings.shape == (2, 8, 8, 32)
        assert embeddings.dim() == 4
    
    def test_decode_roundtrip(self, encoder, sample_board):
        """Test encoding then decoding recovers original board."""
        encoded = encoder.encode_board(sample_board)
        decoded = encoder.decode_board(encoded)
        
        assert decoded == sample_board
    
    def test_decode_batch_roundtrip(self, encoder, sample_board):
        """Test batch encoding then decoding recovers original boards."""
        batch = [sample_board, sample_board]
        encoded = encoder.encode_board_batch(batch)
        decoded = encoder.decode_board(encoded)
        
        assert len(decoded) == 2
        assert decoded[0] == sample_board
        assert decoded[1] == sample_board
    
    def test_embedding_matrix_shape(self, encoder):
        matrix = encoder.embedding_matrix
        assert matrix.shape == (NUM_PIECE_TYPES + 1, 32)
    
    def test_empty_square_embedding_is_zero(self, encoder):
        matrix = encoder.embedding_matrix
        assert torch.all(matrix[-1] == 0)


class TestPieceUtilities:
    """Tests for piece utility functions."""
    
    def test_get_piece_value_white_queen(self):
        assert get_piece_value('Q') == 9.0
    
    def test_get_piece_value_black_queen(self):
        assert get_piece_value('q') == -9.0
    
    def test_get_piece_value_empty(self):
        assert get_piece_value(None) == 0.0
    
    def test_is_white_piece(self):
        assert is_white_piece('P') is True
        assert is_white_piece('p') is False
        assert is_white_piece(None) is False
    
    def test_is_black_piece(self):
        assert is_black_piece('p') is True
        assert is_black_piece('P') is False
        assert is_black_piece(None) is False

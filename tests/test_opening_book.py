"""Tests for opening book functionality."""

import pytest
from src.chess_vision.openings.book import OpeningBook, OpeningLine


class TestOpeningBook:
    """Test cases for OpeningBook class."""
    
    def test_initialization(self):
        """Test opening book initializes with default openings."""
        book = OpeningBook()
        assert len(book.openings) > 0
        assert "C50" in book.openings  # Italian Game
        assert "B20" in book.openings  # Sicilian
    
    def test_lookup_italian_game(self):
        """Test looking up Italian Game by moves."""
        book = OpeningBook()
        moves = ["e4", "e5", "Nf3", "Nc6", "Bc4"]
        
        opening = book.lookup_moves(moves)
        
        assert opening is not None
        assert opening.eco_code == "C50"
        assert opening.name == "Italian Game"
    
    def test_lookup_partial_moves(self):
        """Test lookup with partial move sequence."""
        book = OpeningBook()
        moves = ["e4", "c5"]  # First moves of Sicilian
        
        opening = book.lookup_moves(moves)
        
        assert opening is not None
        assert opening.eco_code == "B20"
    
    def test_lookup_unknown_moves(self):
        """Test lookup returns None for unknown move sequence."""
        book = OpeningBook()
        moves = ["a4", "a5", "b4"]  # Unlikely opening
        
        opening = book.lookup_moves(moves)
        
        assert opening is None
    
    def test_move_normalization_check_symbol(self):
        """Test that check symbols are stripped during lookup."""
        book = OpeningBook()
        # Add a custom opening with check in theory
        moves_with_check = ["e4", "e5", "Nf3+", "Nc6", "Bc4"]
        
        opening = book.lookup_moves(moves_with_check)
        
        # Should still find Italian Game
        assert opening is not None
        assert opening.eco_code == "C50"
    
    def test_move_normalization_capture_notation(self):
        """Test that different capture notations are normalized."""
        book = OpeningBook()
        # Test with colon capture notation (European style)
        book.add_opening(OpeningLine(
            eco_code="TEST",
            name="Test Opening",
            moves=["e4", "d5", "exd5"],
            win_rate_white=0.5,
            win_rate_black=0.3,
            draw_rate=0.2,
            frequency=1000
        ))
        
        # Lookup with colon notation
        moves = ["e4", "d5", "e:d5"]
        opening = book.lookup_moves(moves)
        
        assert opening is not None
        assert opening.eco_code == "TEST"
    
    def test_castling_normalization(self):
        """Test that castling notation variants are normalized."""
        book = OpeningBook()
        
        # All these should be equivalent
        assert book._normalize_move("O-O") == "O-O"
        assert book._normalize_move("0-0") == "O-O"
        assert book._normalize_move("o-o") == "O-O"
        
        assert book._normalize_move("O-O-O") == "O-O-O"
        assert book._normalize_move("0-0-0") == "O-O-O"
    
    def test_get_eco_code(self):
        """Test ECO code retrieval."""
        book = OpeningBook()
        moves = ["d4", "d5", "c4", "e6"]
        
        eco = book.get_eco_code(moves)
        
        assert eco == "D30"  # Queen's Gambit Declined
    
    def test_is_in_book(self):
        """Test checking if moves are in book."""
        book = OpeningBook()
        
        assert book.is_in_book(["e4"]) is True
        assert book.is_in_book(["e4", "e5"]) is True
        assert book.is_in_book(["h4", "h5", "g4"]) is False
    
    def test_get_candidate_moves(self):
        """Test getting candidate moves from position."""
        book = OpeningBook()
        moves = ["e4", "e5", "Nf3", "Nc6"]
        
        candidates = book.get_candidate_moves(moves)
        
        assert len(candidates) > 0
        # Bc4 and Bb5 should be candidates
        candidate_moves = [c[0] for c in candidates]
        assert "Bc4" in candidate_moves or "Bb5" in candidate_moves
    
    def test_add_custom_opening(self):
        """Test adding custom opening to book."""
        book = OpeningBook()
        custom = OpeningLine(
            eco_code="A00",
            name="Custom Opening",
            moves=["g4", "d5", "Bg2"],
            win_rate_white=0.3,
            win_rate_black=0.4,
            draw_rate=0.3,
            frequency=500
        )
        
        book.add_opening(custom)
        
        assert "A00" in book.openings
        assert book.lookup_moves(["g4", "d5", "Bg2"]).name == "Custom Opening"

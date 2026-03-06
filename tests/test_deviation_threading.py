"""Tests for thread safety in deviation analysis."""

import pytest
import threading
import time
from unittest.mock import MagicMock, patch
from concurrent.futures import ThreadPoolExecutor, as_completed

from chess_vision.openings.deviation import DeviationAnalyzer, DeviationAnalysis


class SlowOpeningBook:
    """Mock opening book with artificial delay to expose race conditions."""
    
    def __init__(self, delay: float = 0.1):
        self.delay = delay
        self.lookup_count = 0
        self._lock = threading.Lock()
        
    def lookup(self, moves):
        with self._lock:
            self.lookup_count += 1
        time.sleep(self.delay)
        
        if len(moves) <= 3:
            return {
                'name': 'Test Opening',
                'eco': 'B00',
                'continuations': {'e5': {}, 'd5': {}}
            }
        return None


class TestDeviationThreadSafety:
    """Test thread safety of deviation analyzer."""
    
    def test_concurrent_same_moves_uses_cache(self):
        """Multiple threads analyzing same moves should share computation."""
        book = SlowOpeningBook(delay=0.05)
        analyzer = DeviationAnalyzer(book)
        
        moves = ['e4', 'e5', 'Nf3', 'Nc6', 'Bb5']
        results = []
        errors = []
        
        def analyze():
            try:
                result = analyzer.analyze_game(moves)
                results.append(result)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=analyze) for _ in range(5)]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0, f"Errors occurred: {errors}"
        assert len(results) == 5
        
        # All results should be identical
        first_result = results[0]
        for result in results[1:]:
            assert result.opening_name == first_result.opening_name
            assert result.opening_eco == first_result.opening_eco
            assert result.theoretical_depth == first_result.theoretical_depth
    
    def test_concurrent_different_moves_no_interference(self):
        """Different move sequences should not interfere with each other."""
        book = SlowOpeningBook(delay=0.02)
        analyzer = DeviationAnalyzer(book)
        
        move_sets = [
            ['e4', 'e5', 'Nf3'],
            ['d4', 'd5', 'c4'],
            ['e4', 'c5', 'Nf3'],
            ['Nf3', 'd5', 'g3'],
        ]
        
        results = {}
        errors = []
        lock = threading.Lock()
        
        def analyze(idx, moves):
            try:
                result = analyzer.analyze_game(moves)
                with lock:
                    results[idx] = result
            except Exception as e:
                with lock:
                    errors.append((idx, e))
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = [
                executor.submit(analyze, i, moves)
                for i, moves in enumerate(move_sets)
            ]
            for f in as_completed(futures):
                f.result()  # Raise any exceptions
        
        assert len(errors) == 0, f"Errors: {errors}"
        assert len(results) == 4
        
        # Verify each result matches its input
        for idx, moves in enumerate(move_sets):
            assert results[idx].game_moves == moves
    
    def test_cache_prevents_duplicate_computation(self):
        """Verify cache prevents redundant analysis."""
        book = SlowOpeningBook(delay=0.01)
        analyzer = DeviationAnalyzer(book)
        
        moves = ['e4', 'e5']
        
        # First analysis
        result1 = analyzer.analyze_game(moves)
        initial_lookups = book.lookup_count
        
        # Second analysis should hit cache
        result2 = analyzer.analyze_game(moves)
        
        assert book.lookup_count == initial_lookups  # No new lookups
        assert result1.opening_name == result2.opening_name
    
    def test_clear_cache_thread_safety(self):
        """Clearing cache while analyzing should not cause errors."""
        book = SlowOpeningBook(delay=0.05)
        analyzer = DeviationAnalyzer(book)
        
        errors = []
        
        def analyze_continuously():
            for i in range(10):
                try:
                    moves = ['e4', 'e5', f'move{i}']
                    analyzer.analyze_game(moves)
                except Exception as e:
                    errors.append(e)
        
        def clear_continuously():
            for _ in range(20):
                time.sleep(0.01)
                analyzer.clear_cache()
        
        t1 = threading.Thread(target=analyze_continuously)
        t2 = threading.Thread(target=clear_continuously)
        
        t1.start()
        t2.start()
        t1.join()
        t2.join()
        
        assert len(errors) == 0, f"Errors during concurrent clear: {errors}"
    
    def test_cache_stats_thread_safety(self):
        """Getting cache stats should be thread-safe."""
        book = SlowOpeningBook(delay=0.01)
        analyzer = DeviationAnalyzer(book)
        
        errors = []
        stats_results = []
        
        def analyze_and_stat():
            try:
                moves = ['e4', 'e5', 'Nf3']
                analyzer.analyze_game(moves)
                stats = analyzer.get_cache_stats()
                stats_results.append(stats)
            except Exception as e:
                errors.append(e)
        
        threads = [threading.Thread(target=analyze_and_stat) for _ in range(10)]
        
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        
        assert len(errors) == 0
        # All stats should have valid structure
        for stats in stats_results:
            assert 'size' in stats
            assert 'pending' in stats
            assert isinstance(stats['size'], int)
            assert stats['size'] >= 0


class TestDeviationCacheKey:
    """Test cache key computation."""
    
    def test_same_moves_same_key(self):
        """Identical move lists should produce same cache key."""
        book = MagicMock()
        book.lookup.return_value = None
        analyzer = DeviationAnalyzer(book)
        
        moves = ['e4', 'e5', 'Nf3']
        key1 = analyzer._compute_cache_key(moves)
        key2 = analyzer._compute_cache_key(moves[:])
        
        assert key1 == key2
    
    def test_different_moves_different_key(self):
        """Different move lists should produce different cache keys."""
        book = MagicMock()
        book.lookup.return_value = None
        analyzer = DeviationAnalyzer(book)
        
        key1 = analyzer._compute_cache_key(['e4', 'e5'])
        key2 = analyzer._compute_cache_key(['d4', 'd5'])
        
        assert key1 != key2
    
    def test_order_matters_for_key(self):
        """Move order should affect cache key."""
        book = MagicMock()
        book.lookup.return_value = None
        analyzer = DeviationAnalyzer(book)
        
        key1 = analyzer._compute_cache_key(['e4', 'e5'])
        key2 = analyzer._compute_cache_key(['e5', 'e4'])
        
        assert key1 != key2

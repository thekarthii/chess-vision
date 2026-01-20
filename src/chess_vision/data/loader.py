"""Chess game data loading utilities."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Generator, List, Optional
import chess.pgn


@dataclass
class GameRecord:
    """Represents a single chess game with metadata."""
    
    moves: List[str]
    result: str
    white_elo: Optional[int] = None
    black_elo: Optional[int] = None
    opening: Optional[str] = None
    event: Optional[str] = None
    
    @property
    def winner(self) -> Optional[str]:
        """Return the winner of the game."""
        if self.result == "1-0":
            return "white"
        elif self.result == "0-1":
            return "black"
        elif self.result == "1/2-1/2":
            return "draw"
        return None
    
    @property
    def average_elo(self) -> Optional[float]:
        """Calculate average ELO of both players."""
        if self.white_elo and self.black_elo:
            return (self.white_elo + self.black_elo) / 2
        return self.white_elo or self.black_elo


class ChessDataLoader:
    """Load and iterate over chess games from PGN files."""
    
    def __init__(self, min_elo: int = 2000):
        """
        Initialize the data loader.
        
        Args:
            min_elo: Minimum average ELO to filter games
        """
        self.min_elo = min_elo
        self._file_paths: List[Path] = []
    
    def add_pgn_file(self, path: str | Path) -> None:
        """Add a PGN file to the loader."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"PGN file not found: {path}")
        self._file_paths.append(path)
    
    def add_pgn_directory(self, directory: str | Path, recursive: bool = False) -> int:
        """
        Add all PGN files from a directory.
        
        Args:
            directory: Path to directory containing PGN files
            recursive: Whether to search subdirectories
            
        Returns:
            Number of files added
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory}")
        
        pattern = "**/*.pgn" if recursive else "*.pgn"
        files = list(directory.glob(pattern))
        self._file_paths.extend(files)
        return len(files)
    
    def _parse_elo(self, headers: chess.pgn.Headers, color: str) -> Optional[int]:
        """Parse ELO rating from game headers."""
        key = f"{color}Elo"
        try:
            return int(headers.get(key, ""))
        except ValueError:
            return None
    
    def _game_to_record(self, game: chess.pgn.Game) -> Optional[GameRecord]:
        """Convert a python-chess game to a GameRecord."""
        headers = game.headers
        
        white_elo = self._parse_elo(headers, "White")
        black_elo = self._parse_elo(headers, "Black")
        
        # Filter by minimum ELO
        avg_elo = None
        if white_elo and black_elo:
            avg_elo = (white_elo + black_elo) / 2
        elif white_elo or black_elo:
            avg_elo = white_elo or black_elo
        
        if avg_elo is not None and avg_elo < self.min_elo:
            return None
        
        # Extract moves
        moves = []
        node = game
        while node.variations:
            next_node = node.variation(0)
            moves.append(node.board().san(next_node.move))
            node = next_node
        
        if not moves:
            return None
        
        return GameRecord(
            moves=moves,
            result=headers.get("Result", "*"),
            white_elo=white_elo,
            black_elo=black_elo,
            opening=headers.get("Opening"),
            event=headers.get("Event"),
        )
    
    def iterate_games(self) -> Generator[GameRecord, None, None]:
        """Iterate over all games meeting the filter criteria."""
        for file_path in self._file_paths:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as pgn_file:
                while True:
                    game = chess.pgn.read_game(pgn_file)
                    if game is None:
                        break
                    
                    record = self._game_to_record(game)
                    if record is not None:
                        yield record
    
    def load_all(self, limit: Optional[int] = None) -> List[GameRecord]:
        """
        Load all games into memory.
        
        Args:
            limit: Maximum number of games to load
            
        Returns:
            List of GameRecord objects
        """
        games = []
        for game in self.iterate_games():
            games.append(game)
            if limit and len(games) >= limit:
                break
        return games
    
    def __len__(self) -> int:
        """Return the number of PGN files added."""
        return len(self._file_paths)

"""Board and move encoding for neural network input."""

import numpy as np
import chess
from typing import List, Tuple


class BoardEncoder:
    """
    Encode chess board positions into neural network input tensors.
    
    Uses a 12-channel representation (6 piece types x 2 colors)
    plus additional channels for castling rights, en passant, and turn.
    """
    
    PIECE_CHANNELS = 12  # 6 piece types x 2 colors
    EXTRA_CHANNELS = 5   # castling (4) + turn (1)
    TOTAL_CHANNELS = PIECE_CHANNELS + EXTRA_CHANNELS
    
    PIECE_INDEX = {
        (chess.PAWN, chess.WHITE): 0,
        (chess.KNIGHT, chess.WHITE): 1,
        (chess.BISHOP, chess.WHITE): 2,
        (chess.ROOK, chess.WHITE): 3,
        (chess.QUEEN, chess.WHITE): 4,
        (chess.KING, chess.WHITE): 5,
        (chess.PAWN, chess.BLACK): 6,
        (chess.KNIGHT, chess.BLACK): 7,
        (chess.BISHOP, chess.BLACK): 8,
        (chess.ROOK, chess.BLACK): 9,
        (chess.QUEEN, chess.BLACK): 10,
        (chess.KING, chess.BLACK): 11,
    }
    
    def encode(self, board: chess.Board) -> np.ndarray:
        """
        Encode a board position into a tensor.
        
        Args:
            board: A chess.Board object
            
        Returns:
            numpy array of shape (17, 8, 8)
        """
        tensor = np.zeros((self.TOTAL_CHANNELS, 8, 8), dtype=np.float32)
        
        # Encode pieces
        for square in chess.SQUARES:
            piece = board.piece_at(square)
            if piece:
                channel = self.PIECE_INDEX[(piece.piece_type, piece.color)]
                row = square // 8
                col = square % 8
                tensor[channel, row, col] = 1.0
        
        # Encode castling rights (channels 12-15)
        if board.has_kingside_castling_rights(chess.WHITE):
            tensor[12, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.WHITE):
            tensor[13, :, :] = 1.0
        if board.has_kingside_castling_rights(chess.BLACK):
            tensor[14, :, :] = 1.0
        if board.has_queenside_castling_rights(chess.BLACK):
            tensor[15, :, :] = 1.0
        
        # Encode turn (channel 16)
        if board.turn == chess.WHITE:
            tensor[16, :, :] = 1.0
        
        return tensor
    
    def encode_batch(self, boards: List[chess.Board]) -> np.ndarray:
        """
        Encode multiple board positions.
        
        Args:
            boards: List of chess.Board objects
            
        Returns:
            numpy array of shape (batch_size, 17, 8, 8)
        """
        return np.stack([self.encode(board) for board in boards])


class MoveEncoder:
    """
    Encode chess moves into neural network output format.
    
    Uses a flattened 64x64 representation where each entry
    represents a (from_square, to_square) pair.
    """
    
    NUM_SQUARES = 64
    OUTPUT_SIZE = NUM_SQUARES * NUM_SQUARES  # 4096 possible moves
    
    def move_to_index(self, move: chess.Move) -> int:
        """
        Convert a move to a flat index.
        
        Args:
            move: A chess.Move object
            
        Returns:
            Integer index in range [0, 4095]
        """
        return move.from_square * self.NUM_SQUARES + move.to_square
    
    def index_to_move(self, index: int, board: chess.Board) -> chess.Move:
        """
        Convert an index back to a move.
        
        Args:
            index: Integer index in range [0, 4095]
            board: Current board position (for promotion detection)
            
        Returns:
            A chess.Move object
        """
        from_sq = index // self.NUM_SQUARES
        to_sq = index % self.NUM_SQUARES
        
        move = chess.Move(from_sq, to_sq)
        
        # Check if this is a pawn promotion
        piece = board.piece_at(from_sq)
        if piece and piece.piece_type == chess.PAWN:
            to_rank = chess.square_rank(to_sq)
            if to_rank == 7 or to_rank == 0:
                move = chess.Move(from_sq, to_sq, promotion=chess.QUEEN)
        
        return move
    
    def encode_legal_moves_mask(self, board: chess.Board) -> np.ndarray:
        """
        Create a mask of legal moves for the current position.
        
        Args:
            board: A chess.Board object
            
        Returns:
            numpy array of shape (4096,) with 1s for legal moves
        """
        mask = np.zeros(self.OUTPUT_SIZE, dtype=np.float32)
        
        for move in board.legal_moves:
            idx = self.move_to_index(move)
            mask[idx] = 1.0
        
        return mask
    
    def encode_move_target(self, move: chess.Move) -> np.ndarray:
        """
        Create a one-hot encoding for a target move.
        
        Args:
            move: The target move
            
        Returns:
            numpy array of shape (4096,)
        """
        target = np.zeros(self.OUTPUT_SIZE, dtype=np.float32)
        target[self.move_to_index(move)] = 1.0
        return target
    
    def decode_policy(self, policy: np.ndarray, board: chess.Board, 
                      top_k: int = 5) -> List[Tuple[chess.Move, float]]:
        """
        Decode a policy output into top-k moves with probabilities.
        
        Args:
            policy: Policy output array of shape (4096,)
            board: Current board position
            top_k: Number of top moves to return
            
        Returns:
            List of (move, probability) tuples
        """
        # Mask illegal moves
        legal_mask = self.encode_legal_moves_mask(board)
        masked_policy = policy * legal_mask
        
        # Normalize
        total = masked_policy.sum()
        if total > 0:
            masked_policy /= total
        
        # Get top-k indices
        top_indices = np.argsort(masked_policy)[-top_k:][::-1]
        
        results = []
        for idx in top_indices:
            if masked_policy[idx] > 0:
                move = self.index_to_move(idx, board)
                results.append((move, float(masked_policy[idx])))
        
        return results

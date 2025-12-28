import python-chess
from typing import List


class ChessRules:
    """Light wrapper over python-chess for actions we need."""

    def __init__(self):
        self.board = chess.Board()

    def reset(self):
        self.board.reset()
        return self.board

    def clone(self) -> chess.Board:
        return self.board.copy(stack=False)

    def is_game_over(self) -> bool:
        return self.board.is_game_over()

    def result(self) -> float:
        """Returns game result from White's perspective: 1 for white win, 0 draw, -1 white loss."""
        if not self.board.is_game_over():
            return None
        outcome = self.board.outcome()
        if outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner else -1.0

    def legal_moves(self) -> List[chess.Move]:
        return list(self.board.legal_moves)

    def push(self, move: chess.Move):
        self.board.push(move)

    def pop(self):
        return self.board.pop()

    def turn(self) -> int:
        return 1 if self.board.turn == chess.WHITE else -1

    def fen(self) -> str:
        return self.board.fen()

    def set_fen(self, fen: str):
        self.board.set_fen(fen)


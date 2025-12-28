from __future__ import annotations
from typing import List, Tuple
import numpy as np
import chess

from config import MAX_MOVES_PER_GAME
from chess_env.board import encode_board, legal_move_mask, move_to_index
from mcts.mcts import MCTS

# Return type: list of (planes, pi, value)
Sample = Tuple[np.ndarray, np.ndarray, float]


def play_selfplay_game(mcts: MCTS, seed: int = None) -> List[Sample]:
    if seed is not None:
        np.random.seed(seed)
    board = chess.Board()
    history: List[Tuple[np.ndarray, np.ndarray, int]] = []  # (planes, pi, player)

    move_number = 0
    while not board.is_game_over() and move_number < MAX_MOVES_PER_GAME:
        planes = encode_board(board)
        mask = legal_move_mask(board)
        pi, moves = mcts.search(board, move_number=move_number)
        # If for some reason all zeros, choose uniform over legal
        if pi.sum() == 0:
            legal_indices = [move_to_index(m) for m in board.legal_moves]
            if len(legal_indices) == 0:
                break
            pi = np.zeros_like(pi)
            pi[legal_indices] = 1.0 / len(legal_indices)

        history.append((planes, pi.astype(np.float32), 1 if board.turn == chess.WHITE else -1))

        # Sample move by policy distribution restricted to legal
        legal_moves = list(board.legal_moves)
        legal_indices = [move_to_index(m) for m in legal_moves]
        probs = pi[legal_indices]
        probs = probs / probs.sum() if probs.sum() > 0 else np.ones_like(probs) / len(probs)
        choice = np.random.choice(len(legal_moves), p=probs)
        board.push(legal_moves[choice])

        move_number += 1

    # Determine game result from White POV
    if board.is_game_over():
        outcome = board.outcome()
        if outcome.winner is None:
            result_white = 0.0
        else:
            result_white = 1.0 if outcome.winner == chess.WHITE else -1.0
    else:
        # exceeded max moves, declare draw
        result_white = 0.0

    # Assign values to each state from the current player's POV at that state
    samples: List[Sample] = []
    for planes, pi, player in history:
        z = result_white * player  # if player is black (-1), invert
        samples.append((planes, pi, float(z)))

    return samples

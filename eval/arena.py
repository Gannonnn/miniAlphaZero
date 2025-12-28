from __future__ import annotations
import argparse
import numpy as np
import chess

from config import ARENA_GAMES, NUM_SIMULATIONS
from nn.inference import NNInference
from mcts.mcts import MCTS


def play_game(mcts_white: MCTS, mcts_black: MCTS, seed: int = None) -> float:
    if seed is not None:
        np.random.seed(seed)
    board = chess.Board()
    move_number = 0
    while not board.is_game_over():
        if board.turn == chess.WHITE:
            pi, moves = mcts_white.search(board, move_number)
        else:
            pi, moves = mcts_black.search(board, move_number)
        # choose best move (argmax over pi restricted to legal)
        from chess_env.board import move_to_index
        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 0:
            break
        scores = []
        for m in legal_moves:
            try:
                idx = move_to_index(m)
                scores.append(pi[idx])
            except Exception:
                scores.append(0.0)
        best_i = int(np.argmax(np.array(scores)))
        move = legal_moves[best_i]
        board.push(move)
        move_number += 1
        if move_number > 600:
            break
    outcome = board.outcome()
    if outcome.winner is None:
        return 0.0
    return 1.0 if outcome.winner == chess.WHITE else -1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_a', type=str, required=True, help='Path to white model checkpoint')
    parser.add_argument('--model_b', type=str, required=True, help='Path to black model checkpoint')
    parser.add_argument('--games', type=int, default=ARENA_GAMES)
    parser.add_argument('--sims', type=int, default=NUM_SIMULATIONS)
    args = parser.parse_args()

    nn_a = NNInference()
    nn_a.load(args.model_a)
    nn_b = NNInference()
    nn_b.load(args.model_b)

    mcts_white = MCTS(nn_a, num_simulations=args.sims, add_dirichlet_noise=False)
    mcts_black = MCTS(nn_b, num_simulations=args.sims, add_dirichlet_noise=False)

    scores = []
    for g in range(args.games):
        if g % 2 == 0:
            score = play_game(mcts_white, mcts_black, seed=g)
        else:
            score = -play_game(mcts_black, mcts_white, seed=g)  # swap colors
        scores.append(score)
        print(f"Game {g+1}/{args.games}: score={score}")
    print(f"Mean score over {args.games} games: {np.mean(scores):.3f}")


if __name__ == "__main__":
    main()

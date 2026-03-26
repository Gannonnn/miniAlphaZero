from __future__ import annotations

import argparse
import random
from typing import Tuple

import chess
import numpy as np
import torch

from chess_env.board import move_to_index
from config import DEVICE, SEED
from mcts import MCTS
from model import PolicyValueNet


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _select_agent_move(board: chess.Board, mcts: MCTS, temperature: float) -> chess.Move:
    pi, _ = mcts.run(board, move_number=board.fullmove_number, add_root_noise=False)
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m) for m in legal_moves]
    if not legal_moves:
        raise RuntimeError("No legal moves available.")
    choice = mcts.sample_action(pi, legal_indices, temperature=temperature)
    return legal_moves[choice]


def play_one_game(
    model: torch.nn.Module,
    device: str,
    sims: int,
    max_moves: int,
    agent_is_white: bool,
    temperature: float,
    use_amp: bool,
    policy_topk: int,
    alpha_beta_depth: int,
    alpha_beta_topk: int,
) -> float:
    board = chess.Board()
    mcts = MCTS(
        model=model,
        device=device,
        num_simulations=sims,
        use_amp=use_amp,
        policy_topk=policy_topk,
        alpha_beta_depth=alpha_beta_depth,
        alpha_beta_topk=alpha_beta_topk,
    )
    ply = 0

    while not board.is_game_over() and ply < max_moves:
        is_agent_turn = board.turn == chess.WHITE if agent_is_white else board.turn == chess.BLACK
        if is_agent_turn:
            move = _select_agent_move(board, mcts, temperature=temperature)
        else:
            move = random.choice(list(board.legal_moves))
        board.push(move)
        ply += 1

    if not board.is_game_over():
        return 0.0

    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return 0.0
    agent_won = (outcome.winner == chess.WHITE) if agent_is_white else (outcome.winner == chess.BLACK)
    return 1.0 if agent_won else -1.0


def evaluate(
    model: torch.nn.Module,
    device: str,
    games: int,
    sims: int,
    max_moves: int,
    temperature: float,
    use_amp: bool,
    policy_topk: int,
    alpha_beta_depth: int,
    alpha_beta_topk: int,
) -> Tuple[int, int, int]:
    wins = 0
    draws = 0
    losses = 0
    for g in range(games):
        agent_is_white = (g % 2 == 0)
        result = play_one_game(
            model=model,
            device=device,
            sims=sims,
            max_moves=max_moves,
            agent_is_white=agent_is_white,
            temperature=temperature,
            use_amp=use_amp,
            policy_topk=policy_topk,
            alpha_beta_depth=alpha_beta_depth,
            alpha_beta_topk=alpha_beta_topk,
        )
        if result > 0:
            wins += 1
        elif result < 0:
            losses += 1
        else:
            draws += 1
    return wins, draws, losses


def main():
    parser = argparse.ArgumentParser(description="Evaluate miniAlphaZero checkpoint vs random player")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to model checkpoint (.pt)")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--max_moves", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1e-8, help="0-ish for greedy, >0 for stochastic")
    parser.add_argument("--channels", type=int, default=96)
    parser.add_argument("--res_blocks", type=int, default=6)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--use_amp", type=int, default=1)
    parser.add_argument("--policy_topk", type=int, default=24)
    parser.add_argument("--alpha_beta_depth", type=int, default=2)
    parser.add_argument("--alpha_beta_topk", type=int, default=16)
    args = parser.parse_args()

    _set_seed(args.seed)
    device = DEVICE

    model = PolicyValueNet(channels=args.channels, num_blocks=args.res_blocks).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state)
    model.eval()

    wins, draws, losses = evaluate(
        model=model,
        device=device,
        games=args.games,
        sims=args.sims,
        max_moves=args.max_moves,
        temperature=args.temperature,
        use_amp=bool(args.use_amp),
        policy_topk=args.policy_topk,
        alpha_beta_depth=args.alpha_beta_depth,
        alpha_beta_topk=args.alpha_beta_topk,
    )
    total = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(f"Games: {total} | W-D-L: {wins}-{draws}-{losses}")
    print(f"Score vs random: {score:.3f}")


if __name__ == "__main__":
    main()

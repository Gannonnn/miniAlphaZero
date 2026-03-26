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


def _load_model(path: str, device: str, channels: int, res_blocks: int) -> torch.nn.Module:
    model = PolicyValueNet(channels=channels, num_blocks=res_blocks).to(device)
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


def _pick_move(mcts: MCTS, board: chess.Board, temperature: float) -> chess.Move:
    pi, _ = mcts.run(board, move_number=board.fullmove_number, add_root_noise=False)
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m) for m in legal_moves]
    choice = mcts.sample_action(pi, legal_indices, temperature=temperature)
    return legal_moves[choice]


def play_game(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    device: str,
    sims: int,
    max_moves: int,
    a_is_white: bool,
    temperature: float,
    use_amp: bool,
    policy_topk: int,
    alpha_beta_depth: int,
    alpha_beta_topk: int,
) -> float:
    board = chess.Board()
    mcts_white = MCTS(
        model=model_a if a_is_white else model_b,
        device=device,
        num_simulations=sims,
        use_amp=use_amp,
        policy_topk=policy_topk,
        alpha_beta_depth=alpha_beta_depth,
        alpha_beta_topk=alpha_beta_topk,
    )
    mcts_black = MCTS(
        model=model_b if a_is_white else model_a,
        device=device,
        num_simulations=sims,
        use_amp=use_amp,
        policy_topk=policy_topk,
        alpha_beta_depth=alpha_beta_depth,
        alpha_beta_topk=alpha_beta_topk,
    )

    ply = 0
    while not board.is_game_over() and ply < max_moves:
        mover = mcts_white if board.turn == chess.WHITE else mcts_black
        move = _pick_move(mover, board, temperature=temperature)
        board.push(move)
        ply += 1

    if not board.is_game_over():
        return 0.0
    outcome = board.outcome()
    if outcome is None or outcome.winner is None:
        return 0.0

    a_won = (outcome.winner == chess.WHITE) if a_is_white else (outcome.winner == chess.BLACK)
    return 1.0 if a_won else -1.0


def _elo_diff_from_score(score: float) -> float:
    score = min(max(score, 1e-6), 1.0 - 1e-6)
    return -400.0 * np.log10((1.0 / score) - 1.0)


def evaluate(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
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
        a_is_white = (g % 2 == 0)
        result = play_game(
            model_a=model_a,
            model_b=model_b,
            device=device,
            sims=sims,
            max_moves=max_moves,
            a_is_white=a_is_white,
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
        print(f"Game {g + 1}/{games}: result={result:+.0f} (A as {'white' if a_is_white else 'black'})")
    return wins, draws, losses


def main():
    parser = argparse.ArgumentParser(description="Arena: checkpoint A vs checkpoint B")
    parser.add_argument("--model_a", type=str, required=True, help="Path to checkpoint A (.pt)")
    parser.add_argument("--model_b", type=str, required=True, help="Path to checkpoint B (.pt)")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--max_moves", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=1e-8)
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
    use_amp = bool(args.use_amp)

    model_a = _load_model(args.model_a, device, args.channels, args.res_blocks)
    model_b = _load_model(args.model_b, device, args.channels, args.res_blocks)

    wins, draws, losses = evaluate(
        model_a=model_a,
        model_b=model_b,
        device=device,
        games=args.games,
        sims=args.sims,
        max_moves=args.max_moves,
        temperature=args.temperature,
        use_amp=use_amp,
        policy_topk=args.policy_topk,
        alpha_beta_depth=args.alpha_beta_depth,
        alpha_beta_topk=args.alpha_beta_topk,
    )

    total = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total)
    elo = _elo_diff_from_score(score)

    print("")
    print(f"Model A: {args.model_a}")
    print(f"Model B: {args.model_b}")
    print(f"Device: {device}")
    print(f"Games: {total} | A W-D-L: {wins}-{draws}-{losses}")
    print(f"A score: {score:.3f} | Elo(A-B) ~= {elo:+.1f}")


if __name__ == "__main__":
    main()

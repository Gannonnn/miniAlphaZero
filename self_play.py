from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import chess
import numpy as np
import torch

from chess_env.board import encode_board, move_to_index
from mcts import MCTS

# Sample format: (board_planes, policy_target, value_target)
Sample = Tuple[np.ndarray, np.ndarray, float]


def _position_key(board: chess.Board) -> str:
    # Use only repetition-relevant FEN fields: piece placement, side, castling, en-passant.
    return " ".join(board.fen().split(" ")[:4])


@dataclass
class SelfPlayConfig:
    num_games: int = 60
    max_moves_per_game: int = 256
    num_simulations: int = 100
    temperature: float = 1.0
    temp_cutoff_move: int = 20
    policy_topk: int = 24
    alpha_beta_depth: int = 2
    alpha_beta_topk: int = 16
    use_amp: bool = True

    # Game-quality heuristics.
    resign_enabled: bool = True
    resign_threshold: float = -0.92
    resign_streak: int = 3
    min_resign_move: int = 20
    repetition_draw: bool = True

    # Opening / target shaping.
    opening_heuristic_plies: int = 12
    opening_heuristic_blend: float = 0.25
    value_heuristic_weight: float = 0.10


def _center_control_score(board: chess.Board, color: chess.Color) -> float:
    center = [chess.D4, chess.E4, chess.D5, chess.E5]
    score = 0.0
    for sq in center:
        piece = board.piece_at(sq)
        if piece is not None and piece.color == color:
            score += 1.0
        if board.is_attacked_by(color, sq):
            score += 0.35
    return score


def _king_safety_score(board: chess.Board, color: chess.Color) -> float:
    king_sq = board.king(color)
    if king_sq is None:
        return -5.0

    score = 0.0
    file_idx = chess.square_file(king_sq)
    rank_idx = chess.square_rank(king_sq)
    if color == chess.WHITE and rank_idx == 0 and file_idx in (2, 6):
        score += 1.0
    if color == chess.BLACK and rank_idx == 7 and file_idx in (2, 6):
        score += 1.0

    direction = 1 if color == chess.WHITE else -1
    shield = 0
    for df in (-1, 0, 1):
        f = file_idx + df
        r = rank_idx + direction
        if 0 <= f < 8 and 0 <= r < 8:
            sq = chess.square(f, r)
            p = board.piece_at(sq)
            if p is not None and p.color == color and p.piece_type == chess.PAWN:
                shield += 1
    score += 0.35 * shield
    return score


def _pawn_structure_score(board: chess.Board, color: chess.Color) -> float:
    pawns = list(board.pieces(chess.PAWN, color))
    if not pawns:
        return -2.0

    files = [chess.square_file(sq) for sq in pawns]
    counts = [files.count(f) for f in range(8)]
    doubled = sum(max(0, c - 1) for c in counts)

    isolated = 0
    for f in range(8):
        if counts[f] == 0:
            continue
        left = counts[f - 1] if f > 0 else 0
        right = counts[f + 1] if f < 7 else 0
        if left == 0 and right == 0:
            isolated += counts[f]

    return -0.25 * doubled - 0.15 * isolated


def _position_heuristic_white_pov(board: chess.Board) -> float:
    white = (
        _center_control_score(board, chess.WHITE)
        + _king_safety_score(board, chess.WHITE)
        + _pawn_structure_score(board, chess.WHITE)
    )
    black = (
        _center_control_score(board, chess.BLACK)
        + _king_safety_score(board, chess.BLACK)
        + _pawn_structure_score(board, chess.BLACK)
    )
    raw = white - black
    return float(np.tanh(0.22 * raw))


def _opening_move_distribution(board: chess.Board, legal_moves: List[chess.Move]) -> np.ndarray:
    if not legal_moves:
        return np.array([], dtype=np.float32)

    mover = board.turn
    scores = []
    for move in legal_moves:
        board.push(move)
        white_pov = _position_heuristic_white_pov(board)
        board.pop()
        scores.append(white_pov if mover == chess.WHITE else -white_pov)

    arr = np.array(scores, dtype=np.float32)
    arr = arr - arr.max()
    probs = np.exp(arr)
    probs /= max(1e-8, probs.sum())
    return probs.astype(np.float32)


def play_one_game(model: torch.nn.Module, device: str, cfg: SelfPlayConfig) -> List[Sample]:
    board = chess.Board()
    mcts = MCTS(
        model=model,
        device=device,
        num_simulations=cfg.num_simulations,
        policy_topk=cfg.policy_topk,
        alpha_beta_depth=cfg.alpha_beta_depth,
        alpha_beta_topk=cfg.alpha_beta_topk,
        use_amp=cfg.use_amp,
    )
    history: List[Tuple[np.ndarray, np.ndarray, int, float]] = []

    move_number = 0
    low_value_streak = 0
    resigned_side: chess.Color | None = None
    position_counts: Dict[str, int] = {_position_key(board): 1}
    while not board.is_game_over() and move_number < cfg.max_moves_per_game:
        pi, root_value = mcts.run(board, move_number=move_number, add_root_noise=True)
        legal_moves = list(board.legal_moves)
        legal_indices = [move_to_index(m) for m in legal_moves]
        if not legal_indices:
            break

        # Simple resignation heuristic: repeatedly very low root value.
        if cfg.resign_enabled and move_number >= cfg.min_resign_move:
            if root_value <= cfg.resign_threshold:
                low_value_streak += 1
            else:
                low_value_streak = 0
            if low_value_streak >= cfg.resign_streak:
                resigned_side = board.turn
                break

        # Opening guidance: blend MCTS with lightweight positional heuristics.
        if move_number < cfg.opening_heuristic_plies:
            opening_probs = _opening_move_distribution(board, legal_moves)
            if opening_probs.size > 0:
                blend = float(np.clip(cfg.opening_heuristic_blend, 0.0, 1.0))
                pi = pi.copy()
                pi_legal = pi[legal_indices]
                pi_legal = (1.0 - blend) * pi_legal + blend * opening_probs
                pi[legal_indices] = pi_legal
                pi /= max(1e-8, float(pi.sum()))

        player = 1 if board.turn == chess.WHITE else -1
        heuristic = _position_heuristic_white_pov(board) * player
        history.append((encode_board(board), pi.astype(np.float32), player, float(heuristic)))

        temp = cfg.temperature if move_number < cfg.temp_cutoff_move else 1e-8
        choice = mcts.sample_action(pi, legal_indices, temperature=temp)
        board.push(legal_moves[choice])
        move_number += 1

        key = _position_key(board)
        position_counts[key] = position_counts.get(key, 0) + 1
        if cfg.repetition_draw:
            if position_counts[key] >= 3:
                break
            if board.can_claim_threefold_repetition() or board.can_claim_fifty_moves():
                break

    if resigned_side is not None:
        white_result = -1.0 if resigned_side == chess.WHITE else 1.0
    elif board.is_game_over():
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            white_result = 0.0
        else:
            white_result = 1.0 if outcome.winner == chess.WHITE else -1.0
    else:
        white_result = 0.0

    samples: List[Sample] = []
    for planes, pi, player, heuristic in history:
        z = white_result * player
        z = (1.0 - cfg.value_heuristic_weight) * z + cfg.value_heuristic_weight * heuristic
        z = float(np.clip(z, -1.0, 1.0))
        samples.append((planes, pi, z))
    return samples


def generate_self_play_data(
    model: torch.nn.Module, device: str, cfg: SelfPlayConfig, seed: int | None = None
) -> List[Sample]:
    if seed is not None:
        np.random.seed(seed)
        torch.manual_seed(seed)

    data: List[Sample] = []
    for _ in range(cfg.num_games):
        data.extend(play_one_game(model=model, device=device, cfg=cfg))
    return data

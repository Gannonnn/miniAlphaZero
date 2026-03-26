from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import chess
import numpy as np
import torch

from chess_env.board import move_to_index
from config import DEVICE, SEED
from mcts import MCTS
from model import PolicyValueNet

PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.1,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 100.0,
}


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_model(path: str, device: str, channels: int, res_blocks: int) -> torch.nn.Module:
    state = torch.load(path, map_location=device)
    stem_weight = state.get("stem.0.weight")
    if stem_weight is None:
        raise RuntimeError(f"Checkpoint missing stem.0.weight: {path}")

    # Auto-detect architecture if user leaves defaults or mismatches.
    detected_channels = int(stem_weight.shape[0])
    detected_blocks = len([k for k in state.keys() if k.startswith("backbone.") and k.endswith(".conv1.weight")])
    if detected_blocks <= 0:
        raise RuntimeError(f"Could not infer residual block count from checkpoint: {path}")

    use_channels = channels if channels > 0 else detected_channels
    use_blocks = res_blocks if res_blocks > 0 else detected_blocks

    # If explicit args do not match checkpoint shape, prefer checkpoint shape and warn.
    if channels > 0 and channels != detected_channels:
        print(
            f"[arena] Warning: --channels={channels} does not match checkpoint ({detected_channels}); "
            f"using {detected_channels}."
        )
        use_channels = detected_channels
    if res_blocks > 0 and res_blocks != detected_blocks:
        print(
            f"[arena] Warning: --res_blocks={res_blocks} does not match checkpoint ({detected_blocks}); "
            f"using {detected_blocks}."
        )
        use_blocks = detected_blocks

    model = PolicyValueNet(channels=use_channels, num_blocks=use_blocks).to(device)
    model.load_state_dict(state)
    model.eval()
    return model


def _pick_move(mcts: MCTS, board: chess.Board, temperature: float) -> chess.Move:
    pi, _ = mcts.run(board, move_number=board.fullmove_number, add_root_noise=False)
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m) for m in legal_moves]
    choice = mcts.sample_action(pi, legal_indices, temperature=temperature)
    return legal_moves[choice]


def _aggressive_move_distribution(
    board: chess.Board,
    legal_moves: List[chess.Move],
    capture_bonus: float,
    check_bonus: float,
    promotion_bonus: float,
    pawn_push_bonus: float,
    pawn_7th_bonus: float,
) -> np.ndarray:
    if not legal_moves:
        return np.array([], dtype=np.float32)

    scores = np.zeros((len(legal_moves),), dtype=np.float32)
    for i, mv in enumerate(legal_moves):
        bonus = 0.0
        if board.is_capture(mv):
            captured = board.piece_at(mv.to_square)
            attacker = board.piece_at(mv.from_square)
            captured_v = PIECE_VALUES.get(captured.piece_type, 0.0) if captured is not None else 0.0
            attacker_v = PIECE_VALUES.get(attacker.piece_type, 0.0) if attacker is not None else 0.0
            # Reward captures, but penalize obviously losing trades.
            trade_term = (captured_v - attacker_v)
            bonus += float(capture_bonus) + 0.35 * float(trade_term)
        if board.gives_check(mv):
            bonus += float(check_bonus)
        if mv.promotion is not None:
            bonus += float(promotion_bonus)
        if pawn_push_bonus > 0.0:
            p = board.piece_at(mv.from_square)
            if p is not None and p.piece_type == chess.PAWN and not board.is_capture(mv):
                from_rank = chess.square_rank(mv.from_square)
                to_rank = chess.square_rank(mv.to_square)
                forward = (to_rank - from_rank) if board.turn == chess.WHITE else (from_rank - to_rank)
                if forward > 0:
                    # Favor advancing pawns (especially toward promotion).
                    promo_rank = 7 if board.turn == chess.WHITE else 0
                    dist = abs(promo_rank - to_rank)
                    progress = 1.0 - (dist / 7.0)
                    bonus += float(pawn_push_bonus) * float(np.clip(progress, 0.0, 1.0))
                    if (board.turn == chess.WHITE and to_rank == 6) or (board.turn == chess.BLACK and to_rank == 1):
                        bonus += float(pawn_7th_bonus)
        scores[i] = bonus
    scores = scores - float(scores.max(initial=0.0))
    probs = np.exp(scores)
    probs /= max(1e-8, float(probs.sum()))
    return probs.astype(np.float32)


def _material_balance_for(board: chess.Board, color: chess.Color) -> float:
    values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.1,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
    }
    mine = 0.0
    opp = 0.0
    for pt, v in values.items():
        mine += v * len(board.pieces(pt, color))
        opp += v * len(board.pieces(pt, not color))
    return mine - opp


def _king_edge_score(king_sq: int | None) -> float:
    if king_sq is None:
        return 0.0
    f = chess.square_file(king_sq)
    r = chess.square_rank(king_sq)
    edge_dist = min(f, 7 - f, r, 7 - r)
    # Higher when king is near edge/corner.
    return float(3 - edge_dist)


def _king_distance(a: int | None, b: int | None) -> float:
    if a is None or b is None:
        return 8.0
    fa, ra = chess.square_file(a), chess.square_rank(a)
    fb, rb = chess.square_file(b), chess.square_rank(b)
    return float(abs(fa - fb) + abs(ra - rb))


def _move_blunder_risk(board: chess.Board, move: chess.Move) -> float:
    """
    Cheap tactical sanity check for arena inference-time filtering.
    Returns risk in [0, 1], where 1 means "likely obvious blunder/hang".
    """
    mover = board.turn
    moving_piece = board.piece_at(move.from_square)
    if moving_piece is None:
        return 0.0
    moving_value = PIECE_VALUES.get(moving_piece.piece_type, 0.0)
    captured_piece = board.piece_at(move.to_square)
    captured_value = PIECE_VALUES.get(captured_piece.piece_type, 0.0) if captured_piece is not None else 0.0
    gives_check = board.gives_check(move)

    board.push(move)
    try:
        # Tactical wins should never be filtered.
        if board.is_checkmate():
            return 0.0

        to_sq = move.to_square
        moved_after = board.piece_at(to_sq)
        if moved_after is None:
            return 0.0

        opp = board.turn  # opponent to move after push
        our = not opp
        opp_attackers = list(board.attackers(opp, to_sq))
        if not opp_attackers:
            return 0.0

        def _min_attacker_value(color: chess.Color) -> float:
            vals = []
            for sq in board.attackers(color, to_sq):
                p = board.piece_at(sq)
                if p is not None:
                    vals.append(PIECE_VALUES.get(p.piece_type, 0.0))
            return min(vals) if vals else 100.0

        min_opp = _min_attacker_value(opp)
        min_our = _min_attacker_value(our)
        net_exposed = moving_value - captured_value

        # Strong signal: expensive piece is attackable by much cheaper piece and not adequately defended.
        obvious_hang = (min_opp + 0.5 < net_exposed) and (min_opp + 0.25 < min_our)
        if obvious_hang:
            return 0.6 if gives_check else 1.0

        # Mild risk if piece remains en prise and capture wasn't favorable.
        if min_opp < net_exposed and min_opp < min_our:
            return 0.35 if gives_check else 0.55
        return 0.0
    finally:
        board.pop()


def _mate_pressure_distribution(board: chess.Board, legal_moves: List[chess.Move]) -> np.ndarray:
    """Rule-based endgame conversion guidance for arena (no retraining needed)."""
    if not legal_moves:
        return np.array([], dtype=np.float32)

    mover = board.turn
    base_adv = _material_balance_for(board, mover)
    scores = np.zeros((len(legal_moves),), dtype=np.float32)
    fallback = np.zeros((len(legal_moves),), dtype=np.float32)

    for i, mv in enumerate(legal_moves):
        gave_check = board.gives_check(mv)
        board.push(mv)
        # Hard tactical rules first.
        if board.is_checkmate():
            board.pop()
            scores[i] = 10_000.0
            continue

        # Avoid obvious stalemate blunders when winning.
        if base_adv > 2.5 and board.is_stalemate():
            board.pop()
            scores[i] = -10_000.0
            continue

        opp_king = board.king(board.turn)
        my_king = board.king(not board.turn)
        opp_legal = float(board.legal_moves.count())
        edge = _king_edge_score(opp_king)
        kdist = _king_distance(my_king, opp_king)
        promo_threat = 0.0
        for sq in board.pieces(chess.PAWN, not board.turn):
            rank = chess.square_rank(sq)
            dist = (7 - rank) if (not board.turn) == chess.WHITE else rank
            promo_threat = max(promo_threat, float(6 - min(6, dist)))

        score = 0.0
        if gave_check:
            score += 2.0
        score += 0.9 * edge                 # drive king to edge/corner
        score += 0.35 * (30.0 - opp_legal)  # reduce enemy mobility
        score += 0.2 * promo_threat         # encourage promoting passer
        score += 0.25 * (8.0 - kdist)       # bring king closer in conversion

        # Prefer captures that simplify while ahead.
        if board.move_stack:
            just_moved = board.peek()
            if just_moved in legal_moves:
                pass
        if base_adv > 1.5 and board.is_check():
            score += 0.2

        scores[i] = score
        fallback[i] = 1.0
        board.pop()

    # If we found a forced mate move, return one-hot over best forced move.
    if np.max(scores) >= 9000:
        out = np.zeros_like(scores)
        out[int(np.argmax(scores))] = 1.0
        return out.astype(np.float32)

    # Softmax over heuristic scores (shift for stability).
    scores = scores - float(np.max(scores))
    probs = np.exp(scores)
    probs_sum = float(probs.sum())
    if probs_sum <= 1e-8:
        probs = fallback
        probs_sum = float(probs.sum())
    probs /= max(1e-8, probs_sum)
    return probs.astype(np.float32)


def _pick_move_with_attack_bias(
    mcts: MCTS,
    board: chess.Board,
    temperature: float,
    apply_attack_bias: bool,
    attack_blend: float,
    attack_capture_bonus: float,
    attack_check_bonus: float,
    attack_promotion_bonus: float,
    attack_pawn_push_bonus: float,
    attack_pawn_7th_bonus: float,
    hard_attack_mode: bool,
    backward_non_capture_penalty: float,
    use_mate_heuristics: bool,
    mate_heuristic_blend: float,
    position_counts: Dict[str, int] | None,
    anti_blunder_filter: bool,
    anti_blunder_strength: float,
) -> chess.Move:
    pi, _ = mcts.run(board, move_number=board.fullmove_number, add_root_noise=False)
    legal_moves = list(board.legal_moves)
    legal_indices = [move_to_index(m) for m in legal_moves]
    if apply_attack_bias and legal_moves:
        # Optional hard mode: strongly filter out passive backward non-captures
        # and prefer forcing/tactical moves without retraining.
        if hard_attack_mode:
            preferred = []
            fallback_non_backward = []
            for mv in legal_moves:
                is_capture = board.is_capture(mv)
                gives_check = board.gives_check(mv)
                is_promo = mv.promotion is not None
                favorable_capture = False
                if is_capture:
                    captured = board.piece_at(mv.to_square)
                    attacker = board.piece_at(mv.from_square)
                    captured_v = PIECE_VALUES.get(captured.piece_type, 0.0) if captured is not None else 0.0
                    attacker_v = PIECE_VALUES.get(attacker.piece_type, 0.0) if attacker is not None else 0.0
                    favorable_capture = captured_v >= attacker_v
                from_rank = chess.square_rank(mv.from_square)
                to_rank = chess.square_rank(mv.to_square)
                goes_backward = (to_rank < from_rank) if board.turn == chess.WHITE else (to_rank > from_rank)
                if favorable_capture or gives_check or is_promo:
                    preferred.append(mv)
                elif not goes_backward:
                    fallback_non_backward.append(mv)

            if preferred:
                legal_moves = preferred
                legal_indices = [move_to_index(m) for m in legal_moves]
            elif fallback_non_backward:
                legal_moves = fallback_non_backward
                legal_indices = [move_to_index(m) for m in legal_moves]

        aggr = _aggressive_move_distribution(
            board=board,
            legal_moves=legal_moves,
            capture_bonus=attack_capture_bonus,
            check_bonus=attack_check_bonus,
            promotion_bonus=attack_promotion_bonus,
            pawn_push_bonus=attack_pawn_push_bonus,
            pawn_7th_bonus=attack_pawn_7th_bonus,
        )
        blend = float(np.clip(attack_blend, 0.0, 1.0))
        pi = pi.copy()
        pi_legal = pi[legal_indices]
        pi_legal = (1.0 - blend) * pi_legal + blend * aggr

        # Even outside hard-filtering, down-weight backward non-captures a lot.
        penalty = float(np.clip(backward_non_capture_penalty, 0.0, 0.98))
        if penalty > 0.0:
            for local_i, mv in enumerate(legal_moves):
                if board.is_capture(mv):
                    continue
                from_rank = chess.square_rank(mv.from_square)
                to_rank = chess.square_rank(mv.to_square)
                goes_backward = (to_rank < from_rank) if board.turn == chess.WHITE else (to_rank > from_rank)
                if goes_backward:
                    pi_legal[local_i] *= (1.0 - penalty)

        # Strongly avoid moves that repeat already-seen positions in the same game.
        if position_counts:
            for local_i, mv in enumerate(legal_moves):
                board.push(mv)
                key = _position_key(board)
                seen = position_counts.get(key, 0)
                board.pop()
                if seen >= 1:
                    pi_legal[local_i] *= 0.10

        pi[legal_indices] = pi_legal
        pi /= max(1e-8, float(pi.sum()))

    # Optional conversion layer: push toward practical checkmating technique.
    if use_mate_heuristics and legal_moves:
        mate_probs = _mate_pressure_distribution(board, legal_moves)
        blend = float(np.clip(mate_heuristic_blend, 0.0, 1.0))
        pi = pi.copy()
        pi_legal = pi[legal_indices]
        pi_legal = (1.0 - blend) * pi_legal + blend * mate_probs
        pi[legal_indices] = pi_legal
        pi /= max(1e-8, float(pi.sum()))

    # Always-on tactical safety layer for obvious hangs (normal + attack modes).
    if anti_blunder_filter and legal_moves:
        strength = float(np.clip(anti_blunder_strength, 0.0, 1.0))
        if strength > 0.0:
            pi = pi.copy()
            pi_legal = pi[legal_indices]
            for i, mv in enumerate(legal_moves):
                risk = _move_blunder_risk(board, mv)
                if risk > 0.0:
                    pi_legal[i] *= max(1e-3, 1.0 - strength * risk)
            pi[legal_indices] = pi_legal
            pi /= max(1e-8, float(pi.sum()))
    choice = mcts.sample_action(pi, legal_indices, temperature=temperature)
    return legal_moves[choice]


def _render_board(board: chess.Board) -> str:
    """Simple ASCII board with ranks/files for terminal viewing."""
    rows = str(board).splitlines()
    rendered = []
    for rank_idx, row in enumerate(rows):
        rendered.append(f"{8 - rank_idx} {row}")
    rendered.append("  a b c d e f g h")
    return "\n".join(rendered)


def _render_progress(prefix: str, current: int, total: int, elapsed_sec: float) -> str:
    total = max(1, total)
    current = min(max(current, 0), total)
    width = 28
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    pct = 100.0 * current / total
    eta = 0.0 if current == 0 else max(0.0, elapsed_sec * (total - current) / current)
    return (
        f"{prefix} [{bar}] {current}/{total} ({pct:5.1f}%) "
        f"| elapsed={elapsed_sec:6.1f}s | eta={eta:6.1f}s"
    )


def _position_key(board: chess.Board) -> str:
    # Repetition-relevant FEN fields only.
    return " ".join(board.fen().split(" ")[:4])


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
    show_board: bool,
    move_delay: float,
    forced_attack_color: str,
    attack_blend: float,
    attack_capture_bonus: float,
    attack_check_bonus: float,
    attack_promotion_bonus: float,
    attack_pawn_push_bonus: float,
    attack_pawn_7th_bonus: float,
    hard_attack_mode: bool,
    backward_non_capture_penalty: float,
    use_mate_heuristics: bool,
    mate_heuristic_blend: float,
    anti_blunder_filter: bool,
    anti_blunder_strength: float,
) -> Tuple[float, Dict]:
    board = chess.Board()
    start_fen = board.fen()
    move_log: List[Dict[str, str | int]] = []
    position_counts: Dict[str, int] = {_position_key(board): 1}
    termination = "unknown"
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
        white_to_move = board.turn == chess.WHITE
        mover = mcts_white if white_to_move else mcts_black
        force_attack = (forced_attack_color == "white" and white_to_move) or (
            forced_attack_color == "black" and not white_to_move
        )
        move = _pick_move_with_attack_bias(
            mcts=mover,
            board=board,
            temperature=temperature,
            apply_attack_bias=force_attack,
            attack_blend=attack_blend,
            attack_capture_bonus=attack_capture_bonus,
            attack_check_bonus=attack_check_bonus,
            attack_promotion_bonus=attack_promotion_bonus,
            attack_pawn_push_bonus=attack_pawn_push_bonus,
            attack_pawn_7th_bonus=attack_pawn_7th_bonus,
            hard_attack_mode=hard_attack_mode,
            backward_non_capture_penalty=backward_non_capture_penalty,
            use_mate_heuristics=use_mate_heuristics,
            mate_heuristic_blend=mate_heuristic_blend,
            position_counts=position_counts,
            anti_blunder_filter=anti_blunder_filter,
            anti_blunder_strength=anti_blunder_strength,
        )
        move_san = board.san(move)
        mover_label = "A" if ((white_to_move and a_is_white) or ((not white_to_move) and (not a_is_white))) else "B"
        move_log.append(
            {
                "ply": ply + 1,
                "turn": "white" if white_to_move else "black",
                "player": mover_label,
                "san": move_san,
                "uci": move.uci(),
            }
        )
        board.push(move)
        key = _position_key(board)
        position_counts[key] = position_counts.get(key, 0) + 1
        if show_board:
            print(f"ply {ply + 1:03d} | {'white' if white_to_move else 'black'} ({mover_label}) plays {move_san}")
            print(_render_board(board))
            print("")
            if move_delay > 0:
                time.sleep(move_delay)
        # Prevent long cycles in arena by ending claimable/observed repetitions as draws.
        if position_counts[key] >= 3:
            termination = "threefold_repetition"
            break
        if board.can_claim_fifty_moves():
            termination = "fifty_move_claim"
            break
        ply += 1

    if not board.is_game_over():
        if termination == "unknown":
            termination = "max_moves"
        result = 0.0
    else:
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            termination = "draw"
            result = 0.0
        else:
            termination = "checkmate"
            a_won = (outcome.winner == chess.WHITE) if a_is_white else (outcome.winner == chess.BLACK)
            result = 1.0 if a_won else -1.0

    game_record: Dict = {
        "start_fen": start_fen,
        "final_fen": board.fen(),
        "a_is_white": a_is_white,
        "result": result,
        "termination": termination,
        "ply_count": len(move_log),
        "forced_attack_color": forced_attack_color,
        "moves": move_log,
    }
    return result, game_record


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
    show_board: bool,
    move_delay: float,
    forced_attack_color: str,
    attack_blend: float,
    attack_capture_bonus: float,
    attack_check_bonus: float,
    attack_promotion_bonus: float,
    attack_pawn_push_bonus: float,
    attack_pawn_7th_bonus: float,
    hard_attack_mode: bool,
    backward_non_capture_penalty: float,
    use_mate_heuristics: bool,
    mate_heuristic_blend: float,
    anti_blunder_filter: bool,
    anti_blunder_strength: float,
) -> Tuple[int, int, int, Dict]:
    wins = 0
    draws = 0
    losses = 0
    start_time = time.time()
    last_game_record: Dict = {}
    for g in range(games):
        a_is_white = (g % 2 == 0)
        if show_board:
            print(f"=== Game {g + 1}/{games} | A as {'white' if a_is_white else 'black'} ===")
        result, game_record = play_game(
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
            show_board=show_board,
            move_delay=move_delay,
            forced_attack_color=forced_attack_color,
            attack_blend=attack_blend,
            attack_capture_bonus=attack_capture_bonus,
            attack_check_bonus=attack_check_bonus,
            attack_promotion_bonus=attack_promotion_bonus,
            attack_pawn_push_bonus=attack_pawn_push_bonus,
            attack_pawn_7th_bonus=attack_pawn_7th_bonus,
            hard_attack_mode=hard_attack_mode,
            backward_non_capture_penalty=backward_non_capture_penalty,
            use_mate_heuristics=use_mate_heuristics,
            mate_heuristic_blend=mate_heuristic_blend,
            anti_blunder_filter=anti_blunder_filter,
            anti_blunder_strength=anti_blunder_strength,
        )
        game_record["game_index"] = g + 1
        game_record["games_total"] = games
        last_game_record = game_record
        if result > 0:
            wins += 1
        elif result < 0:
            losses += 1
        else:
            draws += 1
        elapsed = time.time() - start_time
        print(_render_progress("Arena   ", g + 1, games, elapsed))
        print(f"Game {g + 1}/{games}: result={result:+.0f} (A as {'white' if a_is_white else 'black'})")
    return wins, draws, losses, last_game_record


def main():
    parser = argparse.ArgumentParser(description="Arena: checkpoint A vs checkpoint B")
    parser.add_argument("--model_a", type=str, required=True, help="Path to checkpoint A (.pt)")
    parser.add_argument("--model_b", type=str, required=True, help="Path to checkpoint B (.pt)")
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--sims", type=int, default=64)
    parser.add_argument("--max_moves", type=int, default=180)
    parser.add_argument("--temperature", type=float, default=1e-8)
    parser.add_argument("--channels", type=int, default=0, help="0=auto-detect from checkpoint")
    parser.add_argument("--res_blocks", type=int, default=0, help="0=auto-detect from checkpoint")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--use_amp", type=int, default=1)
    parser.add_argument("--policy_topk", type=int, default=24)
    parser.add_argument("--alpha_beta_depth", type=int, default=2)
    parser.add_argument("--alpha_beta_topk", type=int, default=16)
    parser.add_argument("--show_board", type=int, default=0, help="1=print board after each move")
    parser.add_argument("--move_delay", type=float, default=0.0, help="Optional sleep seconds between shown moves")
    parser.add_argument(
        "--forced_attack_color",
        type=str,
        choices=["none", "white", "black"],
        default="none",
        help="Force a side to use attack-biased move selection",
    )
    parser.add_argument("--attack_blend", type=float, default=0.30)
    parser.add_argument("--attack_capture_bonus", type=float, default=0.35)
    parser.add_argument("--attack_check_bonus", type=float, default=0.25)
    parser.add_argument("--attack_promotion_bonus", type=float, default=0.20)
    parser.add_argument("--attack_pawn_push_bonus", type=float, default=0.22)
    parser.add_argument("--attack_pawn_7th_bonus", type=float, default=0.35)
    parser.add_argument("--hard_attack_mode", type=int, default=0, help="1=strongly suppress passive moves")
    parser.add_argument("--attack_backward_non_capture_penalty", type=float, default=0.75)
    parser.add_argument("--use_mate_heuristics", type=int, default=1, help="1=use rule-based mating/conversion bias")
    parser.add_argument("--mate_heuristic_blend", type=float, default=0.65)
    parser.add_argument("--anti_blunder_filter", type=int, default=1, help="1=downweight obvious hanging moves")
    parser.add_argument("--anti_blunder_strength", type=float, default=0.95)
    parser.add_argument(
        "--save_last_game_moves",
        type=str,
        default="",
        help="Optional path to save last game's move log as JSON",
    )
    parser.add_argument(
        "--save_compact",
        type=int,
        default=1,
        help="1=save compact move list (uci only), 0=save full move detail",
    )
    parser.add_argument(
        "--save_attack_pair_moves",
        type=str,
        default="",
        help="Run two test games (white attacks, black attacks) and save both in one JSON file",
    )
    args = parser.parse_args()

    _set_seed(args.seed)
    device = DEVICE
    use_amp = bool(args.use_amp)

    model_a = _load_model(args.model_a, device, args.channels, args.res_blocks)
    model_b = _load_model(args.model_b, device, args.channels, args.res_blocks)

    forced_attack_color = "" if args.forced_attack_color == "none" else args.forced_attack_color
    wins, draws, losses, last_game_record = evaluate(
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
        show_board=bool(args.show_board),
        move_delay=max(0.0, args.move_delay),
        forced_attack_color=forced_attack_color,
        attack_blend=args.attack_blend,
        attack_capture_bonus=args.attack_capture_bonus,
        attack_check_bonus=args.attack_check_bonus,
        attack_promotion_bonus=args.attack_promotion_bonus,
        attack_pawn_push_bonus=args.attack_pawn_push_bonus,
        attack_pawn_7th_bonus=args.attack_pawn_7th_bonus,
        hard_attack_mode=bool(args.hard_attack_mode),
        backward_non_capture_penalty=args.attack_backward_non_capture_penalty,
        use_mate_heuristics=bool(args.use_mate_heuristics),
        mate_heuristic_blend=args.mate_heuristic_blend,
        anti_blunder_filter=bool(args.anti_blunder_filter),
        anti_blunder_strength=args.anti_blunder_strength,
    )

    if args.save_last_game_moves and last_game_record:
        payload = last_game_record
        if bool(args.save_compact):
            payload = dict(last_game_record)
            payload["moves"] = [m["uci"] for m in last_game_record.get("moves", [])]
        with open(args.save_last_game_moves, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"Saved last game moves to: {args.save_last_game_moves}")

    if args.save_attack_pair_moves:
        pair_games: List[Dict] = []
        for attack_color in ("white", "black"):
            print(f"\n[attack test] Running one game with forced_attack_color={attack_color}")
            result, record = play_game(
                model_a=model_a,
                model_b=model_b,
                device=device,
                sims=args.sims,
                max_moves=args.max_moves,
                a_is_white=True,
                temperature=args.temperature,
                use_amp=use_amp,
                policy_topk=args.policy_topk,
                alpha_beta_depth=args.alpha_beta_depth,
                alpha_beta_topk=args.alpha_beta_topk,
                show_board=False,
                move_delay=0.0,
                forced_attack_color=attack_color,
                attack_blend=args.attack_blend,
                attack_capture_bonus=args.attack_capture_bonus,
                attack_check_bonus=args.attack_check_bonus,
                attack_promotion_bonus=args.attack_promotion_bonus,
                attack_pawn_push_bonus=args.attack_pawn_push_bonus,
                attack_pawn_7th_bonus=args.attack_pawn_7th_bonus,
                hard_attack_mode=bool(args.hard_attack_mode),
                backward_non_capture_penalty=args.attack_backward_non_capture_penalty,
                use_mate_heuristics=bool(args.use_mate_heuristics),
                mate_heuristic_blend=args.mate_heuristic_blend,
                anti_blunder_filter=bool(args.anti_blunder_filter),
                anti_blunder_strength=args.anti_blunder_strength,
            )
            record["label"] = f"{attack_color}_attacks"
            record["result"] = result
            if bool(args.save_compact):
                record = dict(record)
                record["moves"] = [m["uci"] for m in record.get("moves", [])]
            pair_games.append(record)

        pair_payload = {
            "type": "attack_pair",
            "model_a": args.model_a,
            "model_b": args.model_b,
            "games": pair_games,
        }
        with open(args.save_attack_pair_moves, "w", encoding="utf-8") as f:
            json.dump(pair_payload, f, indent=2)
        print(f"Saved attack-pair games to: {args.save_attack_pair_moves}")

    total = wins + draws + losses
    score = (wins + 0.5 * draws) / max(1, total)

    print("")
    print(f"Model A: {args.model_a}")
    print(f"Model B: {args.model_b}")
    print(f"Device: {device}")
    print(f"Games: {total} | A W-D-L: {wins}-{draws}-{losses}")
    print(f"A score: {score:.3f}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import os
import random
from dataclasses import dataclass

import numpy as np
import torch

from config import DEVICE, SAVE_DIR, SEED
from model import PolicyValueNet
from self_play import SelfPlayConfig, generate_self_play_data
from train import ReplayBuffer, TrainConfig, train_one_iteration


@dataclass
class RunConfig:
    # Rough 1-2 hour target on GTX 1660 Super (tunable).
    iterations: int = 20
    self_play_games: int = 60
    mcts_sims: int = 100

    # Data/training knobs.
    max_moves_per_game: int = 256
    batch_size: int = 128
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    buffer_capacity: int = 200_000

    # Model size for 1660-class GPUs.
    channels: int = 96
    res_blocks: int = 6

    save_every: int = 1
    save_dir: str = SAVE_DIR
    seed: int = SEED
    use_amp: bool = True

    # MCTS speed controls.
    policy_topk: int = 24
    alpha_beta_depth: int = 2
    alpha_beta_topk: int = 16

    # Self-play quality controls.
    resign_enabled: bool = True
    resign_threshold: float = -0.92
    resign_streak: int = 3
    min_resign_move: int = 20
    repetition_draw: bool = True

    # Opening guidance / value shaping.
    opening_heuristic_plies: int = 12
    opening_heuristic_blend: float = 0.25
    value_heuristic_weight: float = 0.10
    repeat_position_penalty: float = 0.08
    backtrack_move_penalty: float = 0.35
    halfmove_penalty_weight: float = 0.015
    draw_penalty: float = 0.15
    aggression_blend: float = 0.22
    capture_bonus: float = 0.30
    check_bonus: float = 0.22
    promotion_bonus: float = 0.18
    backward_non_capture_penalty: float = 0.55


def _apply_preset(cfg: RunConfig, preset: str) -> RunConfig:
    if preset == "fast":
        cfg.iterations = 12
        cfg.self_play_games = 12
        cfg.mcts_sims = 24
        cfg.max_moves_per_game = 180
        cfg.channels = 64
        cfg.res_blocks = 4
        cfg.batch_size = 128
        cfg.policy_topk = 12
        cfg.alpha_beta_depth = 0
        cfg.alpha_beta_topk = 8
        cfg.opening_heuristic_plies = 0
        cfg.opening_heuristic_blend = 0.20
        cfg.value_heuristic_weight = 0.14
        cfg.repeat_position_penalty = 0.12
        cfg.backtrack_move_penalty = 0.45
        cfg.halfmove_penalty_weight = 0.02
        cfg.draw_penalty = 0.35
        cfg.aggression_blend = 0.38
        cfg.capture_bonus = 0.42
        cfg.check_bonus = 0.34
        cfg.promotion_bonus = 0.24
        cfg.backward_non_capture_penalty = 0.70
        # Keep fast preset stable on consumer GPUs by default.
        cfg.use_amp = False
    elif preset == "quality":
        cfg.iterations = 20
        cfg.self_play_games = 60
        cfg.mcts_sims = 100
        cfg.channels = 96
        cfg.res_blocks = 6
        cfg.batch_size = 128
        cfg.policy_topk = 24
        cfg.alpha_beta_depth = 2
        cfg.alpha_beta_topk = 16
        cfg.opening_heuristic_blend = 0.25
        cfg.value_heuristic_weight = 0.16
        cfg.repeat_position_penalty = 0.12
        cfg.backtrack_move_penalty = 0.35
        cfg.halfmove_penalty_weight = 0.015
        cfg.draw_penalty = 0.28
        cfg.aggression_blend = 0.30
        cfg.capture_bonus = 0.36
        cfg.check_bonus = 0.28
        cfg.promotion_bonus = 0.22
        cfg.backward_non_capture_penalty = 0.60
    return cfg


def _set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="miniAlphaZero chess training loop")
    p.add_argument("--preset", type=str, choices=["custom", "fast", "quality"], default="custom")
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--self_play_games", type=int, default=None)
    p.add_argument("--mcts_sims", type=int, default=None)
    p.add_argument("--max_moves", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--buffer_capacity", type=int, default=None)
    p.add_argument("--channels", type=int, default=None)
    p.add_argument("--res_blocks", type=int, default=None)
    p.add_argument("--save_every", type=int, default=None)
    p.add_argument("--save_dir", type=str, default=None)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--load", type=str, default="")
    p.add_argument("--use_amp", type=int, default=None, help="1=enable cuda autocast, 0=disable")
    p.add_argument("--policy_topk", type=int, default=None)
    p.add_argument("--alpha_beta_depth", type=int, default=None)
    p.add_argument("--alpha_beta_topk", type=int, default=None)
    p.add_argument("--resign_enabled", type=int, default=None, help="1=enable resign, 0=disable")
    p.add_argument("--resign_threshold", type=float, default=None)
    p.add_argument("--resign_streak", type=int, default=None)
    p.add_argument("--min_resign_move", type=int, default=None)
    p.add_argument("--repetition_draw", type=int, default=None, help="1=early draw on repetition claims")
    p.add_argument("--opening_heuristic_plies", type=int, default=None)
    p.add_argument("--opening_heuristic_blend", type=float, default=None)
    p.add_argument("--value_heuristic_weight", type=float, default=None)
    p.add_argument("--repeat_position_penalty", type=float, default=None)
    p.add_argument("--backtrack_move_penalty", type=float, default=None)
    p.add_argument("--halfmove_penalty_weight", type=float, default=None)
    p.add_argument("--draw_penalty", type=float, default=None)
    p.add_argument("--aggression_blend", type=float, default=None)
    p.add_argument("--capture_bonus", type=float, default=None)
    p.add_argument("--check_bonus", type=float, default=None)
    p.add_argument("--promotion_bonus", type=float, default=None)
    p.add_argument("--backward_non_capture_penalty", type=float, default=None)
    return p


def main():
    args = _build_arg_parser().parse_args()
    cfg = RunConfig(seed=args.seed)
    cfg = _apply_preset(cfg, args.preset)

    # CLI values should override the chosen preset when provided.
    if args.iterations is not None:
        cfg.iterations = args.iterations
    if args.self_play_games is not None:
        cfg.self_play_games = args.self_play_games
    if args.mcts_sims is not None:
        cfg.mcts_sims = args.mcts_sims
    if args.max_moves is not None:
        cfg.max_moves_per_game = args.max_moves
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.lr is not None:
        cfg.lr = args.lr
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.buffer_capacity is not None:
        cfg.buffer_capacity = args.buffer_capacity
    if args.channels is not None:
        cfg.channels = args.channels
    if args.res_blocks is not None:
        cfg.res_blocks = args.res_blocks
    if args.save_every is not None:
        cfg.save_every = args.save_every
    if args.save_dir is not None:
        cfg.save_dir = args.save_dir
    if args.use_amp is not None:
        cfg.use_amp = bool(args.use_amp)
    if args.policy_topk is not None:
        cfg.policy_topk = args.policy_topk
    if args.alpha_beta_depth is not None:
        cfg.alpha_beta_depth = args.alpha_beta_depth
    if args.alpha_beta_topk is not None:
        cfg.alpha_beta_topk = args.alpha_beta_topk
    if args.resign_enabled is not None:
        cfg.resign_enabled = bool(args.resign_enabled)
    if args.resign_threshold is not None:
        cfg.resign_threshold = args.resign_threshold
    if args.resign_streak is not None:
        cfg.resign_streak = args.resign_streak
    if args.min_resign_move is not None:
        cfg.min_resign_move = args.min_resign_move
    if args.repetition_draw is not None:
        cfg.repetition_draw = bool(args.repetition_draw)
    if args.opening_heuristic_plies is not None:
        cfg.opening_heuristic_plies = args.opening_heuristic_plies
    if args.opening_heuristic_blend is not None:
        cfg.opening_heuristic_blend = args.opening_heuristic_blend
    if args.value_heuristic_weight is not None:
        cfg.value_heuristic_weight = args.value_heuristic_weight
    if args.repeat_position_penalty is not None:
        cfg.repeat_position_penalty = args.repeat_position_penalty
    if args.backtrack_move_penalty is not None:
        cfg.backtrack_move_penalty = args.backtrack_move_penalty
    if args.halfmove_penalty_weight is not None:
        cfg.halfmove_penalty_weight = args.halfmove_penalty_weight
    if args.draw_penalty is not None:
        cfg.draw_penalty = args.draw_penalty
    if args.aggression_blend is not None:
        cfg.aggression_blend = args.aggression_blend
    if args.capture_bonus is not None:
        cfg.capture_bonus = args.capture_bonus
    if args.check_bonus is not None:
        cfg.check_bonus = args.check_bonus
    if args.promotion_bonus is not None:
        cfg.promotion_bonus = args.promotion_bonus
    if args.backward_non_capture_penalty is not None:
        cfg.backward_non_capture_penalty = args.backward_non_capture_penalty

    # Keep profile outputs separate by default so you can train them in separate runs.
    if args.save_dir is None and args.preset in ("fast", "quality"):
        cfg.save_dir = os.path.join(SAVE_DIR, args.preset)

    os.makedirs(cfg.save_dir, exist_ok=True)
    _set_seed(cfg.seed)
    device = DEVICE

    model = PolicyValueNet(channels=cfg.channels, num_blocks=cfg.res_blocks).to(device)
    if args.load and os.path.isfile(args.load):
        state = torch.load(args.load, map_location=device)
        model.load_state_dict(state)
        print(f"Loaded checkpoint: {args.load}")

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    buffer = ReplayBuffer(capacity=cfg.buffer_capacity)

    print(
        f"Preset={args.preset} | Device={device} | iters={cfg.iterations} | games/iter={cfg.self_play_games} "
        f"| sims={cfg.mcts_sims} | batch={cfg.batch_size} | amp={cfg.use_amp}"
    )

    for iteration in range(1, cfg.iterations + 1):
        sp_cfg = SelfPlayConfig(
            num_games=cfg.self_play_games,
            max_moves_per_game=cfg.max_moves_per_game,
            num_simulations=cfg.mcts_sims,
            policy_topk=cfg.policy_topk,
            alpha_beta_depth=cfg.alpha_beta_depth,
            alpha_beta_topk=cfg.alpha_beta_topk,
            use_amp=cfg.use_amp,
            resign_enabled=cfg.resign_enabled,
            resign_threshold=cfg.resign_threshold,
            resign_streak=cfg.resign_streak,
            min_resign_move=cfg.min_resign_move,
            repetition_draw=cfg.repetition_draw,
            opening_heuristic_plies=cfg.opening_heuristic_plies,
            opening_heuristic_blend=cfg.opening_heuristic_blend,
            value_heuristic_weight=cfg.value_heuristic_weight,
            repeat_position_penalty=cfg.repeat_position_penalty,
            backtrack_move_penalty=cfg.backtrack_move_penalty,
            halfmove_penalty_weight=cfg.halfmove_penalty_weight,
            draw_penalty=cfg.draw_penalty,
            aggression_blend=cfg.aggression_blend,
            capture_bonus=cfg.capture_bonus,
            check_bonus=cfg.check_bonus,
            promotion_bonus=cfg.promotion_bonus,
            backward_non_capture_penalty=cfg.backward_non_capture_penalty,
        )
        samples = generate_self_play_data(model=model, device=device, cfg=sp_cfg, seed=cfg.seed + iteration)
        buffer.add_many(samples)

        metrics = train_one_iteration(
            model=model,
            optimizer=optimizer,
            buffer=buffer,
            device=device,
            cfg=TrainConfig(
                batch_size=cfg.batch_size,
                epochs=cfg.epochs,
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                use_amp=cfg.use_amp,
            ),
        )

        print(
            f"[iter {iteration:02d}] samples={len(samples)} | buffer={len(buffer)} | "
            f"loss={metrics['loss']:.4f} | p={metrics['policy_loss']:.4f} | v={metrics['value_loss']:.4f}"
        )

        if iteration % cfg.save_every == 0:
            ckpt = os.path.join(cfg.save_dir, f"iter_{iteration:03d}.pt")
            torch.save(model.state_dict(), ckpt)
            print(f"Saved {ckpt}")

    final_ckpt = os.path.join(cfg.save_dir, "final.pt")
    torch.save(model.state_dict(), final_ckpt)
    print(f"Done. Final checkpoint: {final_ckpt}")


if __name__ == "__main__":
    main()

import argparse
import os
import numpy as np

from config import (
    SAVE_DIR,
    SELFPLAY_GAMES,
    NUM_SIMULATIONS,
    TRAIN_STEPS,
)
from nn.inference import NNInference
from mcts.mcts import MCTS
from selfplay.buffer import ReplayBuffer
from selfplay.game import play_selfplay_game
from training.train import train_model


def main():
    parser = argparse.ArgumentParser(description="miniAlphaZero Chess")
    parser.add_argument('--selfplay_games', type=int, default=SELFPLAY_GAMES)
    parser.add_argument('--sims', type=int, default=NUM_SIMULATIONS)
    parser.add_argument('--train_epochs', type=int, default=1)
    parser.add_argument('--train_steps', type=int, default=TRAIN_STEPS)  # kept for compatibility
    parser.add_argument('--save', type=str, default=os.path.join(SAVE_DIR, 'checkpoint.pth'))
    parser.add_argument('--load', type=str, default=None)
    args = parser.parse_args()

    # NN and MCTS
    nn = NNInference()
    if args.load and os.path.isfile(args.load):
        nn.load(args.load)
        print(f"Loaded model from {args.load}")
    mcts = MCTS(nn, num_simulations=args.sims, add_dirichlet_noise=True)

    # Self-play buffer
    buffer = ReplayBuffer()

    # Generate self-play games
    total_samples = 0
    for g in range(args.selfplay_games):
        samples = play_selfplay_game(mcts, seed=g)
        buffer.extend(samples)
        total_samples += len(samples)
        print(f"Self-play game {g+1}/{args.selfplay_games} -> {len(samples)} samples (total {total_samples})")

    # Train model
    print("Training...")
    trained_model = train_model(buffer, model=nn.model, epochs=args.train_epochs, save_path=args.save)
    print(f"Saved model to {args.save}")


if __name__ == '__main__':
    main()

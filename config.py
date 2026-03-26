import os

# General
SEED = 42
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"
SAVE_DIR = "checkpoints"
OS_MAKEDIRS_EXIST_OK = True

# Chess encoding
BOARD_CHANNELS = 13  # 12 piece planes + 1 side-to-move
BOARD_SIZE = 8
NUM_SQUARES = BOARD_SIZE * BOARD_SIZE
PROMOTION_PIECES = [None, "n", "b", "r", "q"]
NUM_PROMOS = len(PROMOTION_PIECES)  # 5
POLICY_SIZE = NUM_SQUARES * NUM_SQUARES * NUM_PROMOS  # 20480

# Network
PLANES = BOARD_CHANNELS
CHANNELS = 64
RES_BLOCKS = 3

# MCTS
C_PUCT = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPS = 0.25
NUM_SIMULATIONS = 200
TEMPERATURE = 1.0
TEMP_CUTOFF_MOVE = 10  # after this move, use temp=0 (argmax)

# Self-play
SELFPLAY_GAMES = 2
MAX_MOVES_PER_GAME = 512

# Training
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
EPOCHS = 1
TRAIN_STEPS = 100

# Buffer
BUFFER_CAPACITY = 10000
MINIBATCH_SAMPLE_WITH_REPLACEMENT = True

# Eval
ARENA_GAMES = 10


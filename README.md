# miniAlphaZero (Chess)

A minimal AlphaZero-style training loop for chess using python-chess and PyTorch. This project is intentionally compact and educational rather than highly optimized.

## Features
- Chess environment wrapper around `python-chess`.
- Simple board and move encoding to build fixed-size policy output.
- Lightweight CNN policy+value network in PyTorch.
- MCTS with PUCT for policy improvement.
- Self-play game generator and replay buffer.
- Supervised-style training on self-play targets.
- Simple evaluation arena to compare two checkpoints.

## Requirements
- Python 3.9+
- PyTorch (CPU is fine to start)
- python-chess
- numpy

Install:
```
pip install torch python-chess numpy
```

## Project Structure
```
minialphazero/
├── chess_env/
│   ├── board.py          # State encoding, move encoding
│   ├── rules.py          # Wrapper around python-chess
├── nn/
│   ├── model.py          # PyTorch NN (policy + value)
│   ├── inference.py      # NN interface used by MCTS
├── mcts/
│   ├── node.py
│   ├── mcts.py
│   ├── puct.py
├── selfplay/
│   ├── game.py
│   ├── buffer.py
├── training/
│   ├── train.py
│   ├── loss.py
├── eval/
│   ├── arena.py
├── config.py
├── main.py
└── README.md
```

## Quick Start
1. Generate some self-play and train a tiny model:
```
python -m main --selfplay_steps 50 --train_steps 50
```

2. Evaluate a checkpoint against another (same model twice just for demo):
```
python -m eval.arena --model_a checkpoint.pth --model_b checkpoint.pth --games 10
```

## Notes
- The move space is a fixed-size 20,480 vector indexed by `(from_square, to_square, promotion)` where promotion ∈ {None, N, B, R, Q}. Illegal moves are masked out before softmax.
- Input planes: 12 piece-type planes (6 per color) + 1 side-to-move plane = shape `(13, 8, 8)`.
- This is educational code; for performance and strength, many enhancements are possible (history planes, castling/ep info, better architecture, dirichlet noise, resignation logic, etc.).

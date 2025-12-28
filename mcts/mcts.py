from __future__ import annotations
from typing import Tuple, List
import numpy as np
import chess

from config import NUM_SIMULATIONS, DIRICHLET_ALPHA, DIRICHLET_EPS, TEMP_CUTOFF_MOVE, TEMPERATURE
from chess_env.board import encode_board, legal_move_mask, move_to_index, index_to_move
from mcts.node import Node
from mcts.puct import softmax_temperature
from nn.inference import NNInference


class MCTS:
    def __init__(self, nn: NNInference, num_simulations: int = NUM_SIMULATIONS, add_dirichlet_noise: bool = True):
        self.nn = nn
        self.num_simulations = num_simulations
        self.add_dirichlet_noise = add_dirichlet_noise

    def search(self, board: chess.Board, move_number: int = 0) -> Tuple[np.ndarray, List[chess.Move]]:
        root = Node(parent=None, prior=1.0, to_play=1 if board.turn == chess.WHITE else -1)
        planes = encode_board(board)
        mask = legal_move_mask(board)
        policy, value = self.nn.predict(planes, mask)

        legal_moves = list(board.legal_moves)
        legal_indices = [move_to_index(m) for m in legal_moves]

        priors = policy.copy()
        # Dirichlet noise at root for exploration
        if self.add_dirichlet_noise and len(legal_indices) > 0:
            noise = np.random.dirichlet([DIRICHLET_ALPHA] * len(legal_indices))
            priors_subset = priors[legal_indices]
            priors_subset = (1 - DIRICHLET_EPS) * priors_subset + DIRICHLET_EPS * noise
            priors[legal_indices] = priors_subset

        root.expand(legal_indices, legal_moves, priors, root.to_play)

        for _ in range(self.num_simulations):
            node = root
            sim_board = board.copy(stack=False)

            # Selection
            while node.is_expanded() and len(node.children) > 0:
                a = node.best_child(total_visits=max(1, node.visit_count))
                move = node.moves[a]
                sim_board.push(move)
                node = node.children[a]

            # Evaluation of leaf
            if sim_board.is_game_over():
                outcome = sim_board.outcome()
                if outcome.winner is None:
                    leaf_value = 0.0
                else:
                    leaf_value = 1.0 if outcome.winner == (sim_board.turn == chess.WHITE) else -1.0
                node.backup(leaf_value)
                continue

            planes = encode_board(sim_board)
            mask = legal_move_mask(sim_board)
            policy, value = self.nn.predict(planes, mask)

            legal_moves = list(sim_board.legal_moves)
            legal_indices = [move_to_index(m) for m in legal_moves]
            node.expand(legal_indices, legal_moves, policy, node.to_play)

            # Backup from value (value is for side to move at leaf)
            node.backup(value)

        # Build policy target from visit counts at root
        visit_counts = np.zeros_like(policy)
        for a, child in root.children.items():
            visit_counts[a] = child.visit_count
        if visit_counts.sum() > 0:
            pi = visit_counts / visit_counts.sum()
        else:
            pi = policy

        # Temperature schedule
        temp = TEMPERATURE if move_number < TEMP_CUTOFF_MOVE else 1e-8
        pi_temp = softmax_temperature(pi, temperature=temp)

        # Return also the mapping of indices to moves for action sampling
        moves = [root.moves[a] for a in root.children.keys()]
        return pi_temp, moves

from __future__ import annotations
from typing import Dict, Optional
import numpy as np
import chess

from config import C_PUCT


class Node:
    def __init__(self, parent: Optional[Node], prior: float, to_play: int):
        self.parent = parent
        self.prior = float(prior)
        self.to_play = to_play  # 1 for white, -1 for black (player who will move at this node)

        self.visit_count = 0
        self.value_sum = 0.0
        self.children: Dict[int, Node] = {}
        self.moves: Dict[int, chess.Move] = {}

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def expand(self, legal_indices, legal_moves, priors: np.ndarray, to_play: int):
        self.to_play = to_play
        for idx, move in zip(legal_indices, legal_moves):
            p = float(priors[idx])
            child = Node(parent=self, prior=p, to_play=-to_play)
            self.children[idx] = child
            self.moves[idx] = move

    def best_child(self, total_visits: int) -> int:
        """Return action index (policy index) of best child by PUCT."""
        best_score = -1e9
        best_a = None
        for a, child in self.children.items():
            q = -child.value  # value from current player's perspective: child.value is for child.to_play
            u = C_PUCT * child.prior * (np.sqrt(total_visits) / (1 + child.visit_count))
            score = q + u
            if score > best_score:
                best_score = score
                best_a = a
        return best_a

    def backup(self, value: float):
        """Back up value to ancestors, alternating sign per ply."""
        node: Optional[Node] = self
        v = value
        while node is not None:
            node.visit_count += 1
            node.value_sum += v
            v = -v
            node = node.parent

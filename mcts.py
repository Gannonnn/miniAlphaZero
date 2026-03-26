from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import chess
import numpy as np
import torch

from chess_env.board import encode_board, legal_move_mask, move_to_index
from config import C_PUCT, DIRICHLET_ALPHA, DIRICHLET_EPS, POLICY_SIZE


@dataclass
class Node:
    prior: float
    to_play: int
    parent: "Node | None" = None
    visit_count: int = 0
    value_sum: float = 0.0
    children: Dict[int, "Node"] = field(default_factory=dict)
    moves: Dict[int, chess.Move] = field(default_factory=dict)

    @property
    def value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expanded(self) -> bool:
        return len(self.children) > 0

    def expand(self, legal_indices: List[int], legal_moves: List[chess.Move], priors: np.ndarray):
        for idx, move in zip(legal_indices, legal_moves):
            self.children[idx] = Node(
                prior=float(priors[idx]),
                to_play=-self.to_play,
                parent=self,
            )
            self.moves[idx] = move

    def select_action(self, c_puct: float) -> int:
        total_visits = max(1, self.visit_count)
        best_score = -1e9
        best_action = -1
        for action, child in self.children.items():
            q = -child.value
            u = c_puct * child.prior * (np.sqrt(total_visits) / (1 + child.visit_count))
            score = q + u
            if score > best_score:
                best_score = score
                best_action = action
        return best_action


class MCTS:
    def __init__(
        self,
        model: torch.nn.Module,
        device: str,
        num_simulations: int,
        c_puct: float = C_PUCT,
        dirichlet_alpha: float = DIRICHLET_ALPHA,
        dirichlet_eps: float = DIRICHLET_EPS,
        policy_topk: int = 24,
        alpha_beta_depth: int = 2,
        alpha_beta_topk: int = 16,
        use_amp: bool = True,
    ):
        self.model = model
        self.device = device
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.policy_topk = max(1, int(policy_topk))
        self.alpha_beta_depth = max(0, int(alpha_beta_depth))
        self.alpha_beta_topk = max(1, int(alpha_beta_topk))
        self.use_amp = bool(use_amp and str(device).startswith("cuda"))

    @staticmethod
    def _material_score(board: chess.Board) -> float:
        values = {
            chess.PAWN: 1.0,
            chess.KNIGHT: 3.0,
            chess.BISHOP: 3.1,
            chess.ROOK: 5.0,
            chess.QUEEN: 9.0,
            chess.KING: 0.0,
        }
        score = 0.0
        for pt, val in values.items():
            score += val * (len(board.pieces(pt, chess.WHITE)) - len(board.pieces(pt, chess.BLACK)))
        return score

    @classmethod
    def _quick_eval(cls, board: chess.Board) -> float:
        if board.is_checkmate():
            return -999.0
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0.0
        # White POV score: material + small mobility term.
        white_to_move = 1.0 if board.turn == chess.WHITE else -1.0
        mobility = float(board.legal_moves.count()) * white_to_move
        return cls._material_score(board) + 0.02 * mobility

    @classmethod
    def _alpha_beta(
        cls, board: chess.Board, depth: int, alpha: float, beta: float, maximizing: bool
    ) -> float:
        if depth == 0 or board.is_game_over():
            return cls._quick_eval(board)

        if maximizing:
            value = -1e9
            for move in board.legal_moves:
                board.push(move)
                value = max(value, cls._alpha_beta(board, depth - 1, alpha, beta, False))
                board.pop()
                alpha = max(alpha, value)
                if alpha >= beta:
                    break
            return value

        value = 1e9
        for move in board.legal_moves:
            board.push(move)
            value = min(value, cls._alpha_beta(board, depth - 1, alpha, beta, True))
            board.pop()
            beta = min(beta, value)
            if alpha >= beta:
                break
        return value

    def _prune_moves_alpha_beta(
        self, board: chess.Board, legal_moves: List[chess.Move], legal_indices: List[int]
    ) -> Tuple[List[chess.Move], List[int]]:
        if self.alpha_beta_depth <= 0 or len(legal_moves) <= self.alpha_beta_topk:
            return legal_moves, legal_indices

        scored: List[Tuple[float, int, chess.Move]] = []
        maximizing_for_white = board.turn == chess.WHITE
        for idx, move in zip(legal_indices, legal_moves):
            board.push(move)
            score = self._alpha_beta(
                board,
                depth=self.alpha_beta_depth - 1,
                alpha=-1e9,
                beta=1e9,
                maximizing=not maximizing_for_white,
            )
            board.pop()
            scored.append((score, idx, move))

        scored.sort(key=lambda x: x[0], reverse=maximizing_for_white)
        kept = scored[: self.alpha_beta_topk]
        new_indices = [k[1] for k in kept]
        new_moves = [k[2] for k in kept]
        return new_moves, new_indices

    def _policy_topk_filter(
        self, legal_moves: List[chess.Move], legal_indices: List[int], priors: np.ndarray
    ) -> Tuple[List[chess.Move], List[int]]:
        if len(legal_indices) <= self.policy_topk:
            return legal_moves, legal_indices

        pairs = sorted(
            zip(legal_indices, legal_moves),
            key=lambda p: float(priors[p[0]]),
            reverse=True,
        )[: self.policy_topk]
        top_indices = [p[0] for p in pairs]
        top_moves = [p[1] for p in pairs]
        return top_moves, top_indices

    @torch.no_grad()
    def _predict(self, board: chess.Board) -> Tuple[np.ndarray, float]:
        x = torch.from_numpy(encode_board(board)).unsqueeze(0).to(self.device)
        if self.use_amp:
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=True,
            ):
                p_logits, v = self.model(x)
        else:
            p_logits, v = self.model(x)
        p = torch.softmax(p_logits.squeeze(0), dim=0).cpu().numpy().astype(np.float32)

        mask = legal_move_mask(board)
        p *= mask
        s = p.sum()
        if s > 0:
            p /= s
        else:
            legal = np.where(mask > 0)[0]
            if len(legal) > 0:
                p[legal] = 1.0 / len(legal)
        return p, float(v.item())

    def _terminal_value_for_side_to_move(self, board: chess.Board) -> float:
        outcome = board.outcome()
        if outcome is None or outcome.winner is None:
            return 0.0
        return 1.0 if outcome.winner == board.turn else -1.0

    def _backup(self, node: Node, value: float):
        v = value
        cur = node
        while cur is not None:
            cur.visit_count += 1
            cur.value_sum += v
            v = -v
            cur = cur.parent

    def run(
        self, board: chess.Board, move_number: int = 0, add_root_noise: bool = True
    ) -> Tuple[np.ndarray, float]:
        root = Node(prior=1.0, to_play=1 if board.turn == chess.WHITE else -1)
        priors, root_value = self._predict(board)
        legal_moves = list(board.legal_moves)
        legal_indices = [move_to_index(m) for m in legal_moves]
        legal_moves, legal_indices = self._prune_moves_alpha_beta(board, legal_moves, legal_indices)

        if add_root_noise and legal_indices:
            noise = np.random.dirichlet([self.dirichlet_alpha] * len(legal_indices))
            root_priors = priors[legal_indices]
            root_priors = (1 - self.dirichlet_eps) * root_priors + self.dirichlet_eps * noise
            priors = priors.copy()
            priors[legal_indices] = root_priors

        root.expand(legal_indices, legal_moves, priors)

        for _ in range(self.num_simulations):
            node = root
            sim_board = board.copy(stack=False)

            while node.expanded() and node.children:
                action = node.select_action(self.c_puct)
                sim_board.push(node.moves[action])
                node = node.children[action]

            if sim_board.is_game_over():
                leaf_value = self._terminal_value_for_side_to_move(sim_board)
                self._backup(node, leaf_value)
                continue

            priors, leaf_value = self._predict(sim_board)
            legal_moves = list(sim_board.legal_moves)
            legal_indices = [move_to_index(m) for m in legal_moves]
            legal_moves, legal_indices = self._policy_topk_filter(legal_moves, legal_indices, priors)
            node.expand(legal_indices, legal_moves, priors)
            self._backup(node, leaf_value)

        visit_counts = np.zeros((POLICY_SIZE,), dtype=np.float32)
        for action, child in root.children.items():
            visit_counts[action] = child.visit_count
        s = visit_counts.sum()
        if s > 0:
            return visit_counts / s, root_value
        return priors, root_value

    @staticmethod
    def sample_action(pi: np.ndarray, legal_indices: List[int], temperature: float) -> int:
        probs = pi[legal_indices].astype(np.float64)
        if probs.sum() <= 0:
            probs = np.ones_like(probs) / len(probs)
        elif temperature <= 1e-6:
            out = np.zeros_like(probs)
            out[np.argmax(probs)] = 1.0
            probs = out
        else:
            probs = np.power(probs, 1.0 / temperature)
            probs /= probs.sum()
        return int(np.random.choice(len(legal_indices), p=probs))

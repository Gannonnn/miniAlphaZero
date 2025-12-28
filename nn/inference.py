from typing import Tuple
import numpy as np
import torch

from config import DEVICE, POLICY_SIZE
from nn.model import PolicyValueNet
from chess_env.board import legal_move_mask


class NNInference:
    def __init__(self, model: PolicyValueNet = None):
        self.model = model or PolicyValueNet()
        self.model.to(DEVICE)
        self.model.eval()

    @torch.no_grad()
    def predict(self, planes: np.ndarray, legal_mask: np.ndarray) -> Tuple[np.ndarray, float]:
        """Returns (policy_probs over all moves with illegal masked to 0, value in [-1,1])."""
        x = torch.from_numpy(planes).unsqueeze(0).to(DEVICE)
        p_logits, v = self.model(x)
        p = p_logits.squeeze(0).float().cpu().numpy()
        # mask
        p = p - p.max()  # stability
        p = np.exp(p) * legal_mask
        s = p.sum()
        if s > 0:
            p /= s
        else:
            # if no legal moves (should only happen at terminal), uniform over zeros stays zeros
            p = np.zeros_like(p)
        return p, float(v.item())

    def load(self, path: str):
        state = torch.load(path, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.to(DEVICE)
        self.model.eval()

    def save(self, path: str):
        import os
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        torch.save(self.model.state_dict(), path)

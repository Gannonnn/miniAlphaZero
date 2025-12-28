from typing import Tuple
import torch
import torch.nn as nn


class AlphaZeroLoss(nn.Module):
    """Combined loss: policy cross-entropy + value MSE.
    Targets:
      - pi: target policy distribution over all moves (N visits normalized)
      - z: scalar value in [-1,1]
    Model outputs:
      - p_logits: unnormalized logits over moves
      - v: predicted value in [-1,1]
    """

    def __init__(self):
        super().__init__()
        self.value_loss = nn.MSELoss()
        self.log_softmax = nn.LogSoftmax(dim=1)

    def forward(self, p_logits: torch.Tensor, v: torch.Tensor, pi: torch.Tensor, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logp = self.log_softmax(p_logits)
        policy_loss = -(pi * logp).sum(dim=1).mean()
        value_loss = self.value_loss(v, z)
        loss = policy_loss + value_loss
        return loss, policy_loss.detach(), value_loss.detach()

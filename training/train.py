from __future__ import annotations
from typing import List, Tuple
import os
import numpy as np
import torch
import torch.optim as optim

from config import DEVICE, BATCH_SIZE, LR, WEIGHT_DECAY, EPOCHS, SAVE_DIR
from nn.model import PolicyValueNet
from training.loss import AlphaZeroLoss
from selfplay.buffer import ReplayBuffer, Sample


def collate_batch(batch: List[Sample]):
    planes = np.stack([s[0] for s in batch], axis=0).astype(np.float32)
    pi = np.stack([s[1] for s in batch], axis=0).astype(np.float32)
    z = np.array([s[2] for s in batch], dtype=np.float32)

    x = torch.from_numpy(planes).to(DEVICE)
    pi_t = torch.from_numpy(pi).to(DEVICE)
    z_t = torch.from_numpy(z).to(DEVICE)
    return x, pi_t, z_t


def train_model(buffer: ReplayBuffer,
                model: PolicyValueNet = None,
                epochs: int = EPOCHS,
                batch_size: int = BATCH_SIZE,
                lr: float = LR,
                weight_decay: float = WEIGHT_DECAY,
                save_path: str = None) -> PolicyValueNet:
    if model is None:
        model = PolicyValueNet()
    model.to(DEVICE)
    model.train()

    criterion = AlphaZeroLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    for epoch in range(epochs):
        # Simple number of steps proportional to buffer size
        steps = max(1, len(buffer) // max(1, batch_size))
        for _ in range(steps):
            batch = buffer.sample(batch_size)
            if len(batch) == 0:
                continue
            x, pi_t, z_t = collate_batch(batch)
            p_logits, v = model(x)
            loss, pl, vl = criterion(p_logits, v, pi_t, z_t)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
        torch.save(model.state_dict(), save_path)

    return model

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F

# Sample format: (board_planes, policy_target, value_target)
Sample = Tuple[np.ndarray, np.ndarray, float]


def _render_progress(prefix: str, current: int, total: int, width: int = 28) -> str:
    total = max(1, total)
    current = min(max(current, 0), total)
    filled = int(width * current / total)
    bar = "#" * filled + "-" * (width - filled)
    pct = 100.0 * current / total
    return f"{prefix} [{bar}] {current}/{total} ({pct:5.1f}%)"


class ReplayBuffer:
    def __init__(self, capacity: int = 200_000):
        self._data: Deque[Sample] = deque(maxlen=capacity)
        self._cache: List[Sample] | None = None

    def __len__(self) -> int:
        return len(self._data)

    def add_many(self, samples: List[Sample]):
        self._data.extend(samples)
        self._cache = None

    def sample(self, batch_size: int) -> List[Sample]:
        if len(self._data) == 0:
            return []
        if self._cache is None:
            # Materialize once after writes; avoids rebuilding a list every batch step.
            self._cache = list(self._data)
        idx = np.random.randint(0, len(self._data), size=batch_size)
        return [self._cache[i] for i in idx]


@dataclass
class TrainConfig:
    batch_size: int = 128
    epochs: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0
    use_amp: bool = True


def _to_tensors(batch: List[Sample], device: str):
    planes = np.stack([b[0] for b in batch]).astype(np.float32)
    pi = np.stack([b[1] for b in batch]).astype(np.float32)
    z = np.array([b[2] for b in batch], dtype=np.float32)

    x = torch.from_numpy(planes).to(device)
    target_pi = torch.from_numpy(pi).to(device)
    target_z = torch.from_numpy(z).to(device)
    return x, target_pi, target_z


def train_one_iteration(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    buffer: ReplayBuffer,
    device: str,
    cfg: TrainConfig,
) -> Dict[str, float]:
    model.train()
    if len(buffer) == 0:
        return {"loss": 0.0, "policy_loss": 0.0, "value_loss": 0.0}

    steps = max(1, len(buffer) // cfg.batch_size)
    total_steps = max(1, cfg.epochs * steps)
    done_steps = 0
    running_loss = 0.0
    running_policy = 0.0
    running_value = 0.0
    use_amp = bool(cfg.use_amp and str(device).startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for _ in range(cfg.epochs):
        for _ in range(steps):
            batch = buffer.sample(cfg.batch_size)
            x, target_pi, target_z = _to_tensors(batch, device)

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=use_amp,
            ):
                policy_logits, value = model(x)
                log_probs = torch.log_softmax(policy_logits, dim=1)
                policy_loss = -(target_pi * log_probs).sum(dim=1).mean()
                value_loss = F.mse_loss(value, target_z)
                loss = policy_loss + value_loss

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())
            running_policy += float(policy_loss.item())
            running_value += float(value_loss.item())
            done_steps += 1
            print(_render_progress("Training ", done_steps, total_steps), end="\r", flush=True)

    if total_steps > 0:
        print()

    denom = max(1, steps * cfg.epochs)
    return {
        "loss": running_loss / denom,
        "policy_loss": running_policy / denom,
        "value_loss": running_value / denom,
    }

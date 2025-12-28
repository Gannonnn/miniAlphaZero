from __future__ import annotations
from typing import List, Tuple
import random
import numpy as np

from config import BUFFER_CAPACITY, MINIBATCH_SAMPLE_WITH_REPLACEMENT

# A sample is (planes: np.ndarray [C,8,8], policy: np.ndarray [policy_size], value: float)
Sample = Tuple[np.ndarray, np.ndarray, float]


class ReplayBuffer:
    def __init__(self, capacity: int = BUFFER_CAPACITY):
        self.capacity = int(capacity)
        self.storage: List[Sample] = []
        self.idx = 0

    def __len__(self):
        return len(self.storage)

    def add(self, sample: Sample):
        if len(self.storage) < self.capacity:
            self.storage.append(sample)
        else:
            self.storage[self.idx] = sample
        self.idx = (self.idx + 1) % self.capacity

    def extend(self, samples: List[Sample]):
        for s in samples:
            self.add(s)

    def sample(self, batch_size: int) -> List[Sample]:
        if len(self.storage) == 0:
            return []
        if MINIBATCH_SAMPLE_WITH_REPLACEMENT:
            return [random.choice(self.storage) for _ in range(batch_size)]
        else:
            return random.sample(self.storage, k=min(batch_size, len(self.storage)))

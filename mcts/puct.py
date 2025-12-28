import numpy as np


def softmax_temperature(policy: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 1e-6:
        out = np.zeros_like(policy)
        if policy.size > 0:
            out[np.argmax(policy)] = 1.0
        return out
    p = np.power(policy, 1.0 / temperature)
    s = p.sum()
    if s > 0:
        return p / s
    return np.zeros_like(policy)

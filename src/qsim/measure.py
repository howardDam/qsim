import numpy as np
from .state import num_qubits

def marginal_probabilities(psi, qubits): raise NotImplementedError
def measure(psi, qubits, rng=None): raise NotImplementedError

def sample_counts(psi, shots, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    n = num_qubits(psi)
    p = np.abs(psi) ** 2
    draws = rng.choice(len(p), size=shots, p=p / p.sum())
    counts = {}
    for d in draws:
        key = format(int(d), f"0{n}b")
        counts[key] = counts.get(key, 0) + 1
    return counts

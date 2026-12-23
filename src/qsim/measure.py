import numpy as np
from .state import num_qubits

def marginal_probabilities(psi, qubits):
    p = np.zeros(2 ** len(qubits))
    for i in range(len(psi)):
        p[_outcome_of(i, qubits)] += abs(psi[i]) ** 2
    return p

def measure(psi, qubits, rng=None):
    if rng is None:
        rng = np.random.default_rng()
    p = marginal_probabilities(psi, qubits)
    outcome = int(rng.choice(len(p), p=p / p.sum()))
    new = np.zeros_like(psi)
    for i in range(len(psi)):
        if _outcome_of(i, qubits) == outcome:
            new[i] = psi[i]
    new = new / np.linalg.norm(new)
    return outcome, new

def _outcome_of(i, qubits):
    outcome = 0
    for pos, q in enumerate(qubits):
        bit = (i // 2**q) % 2          # the bit of qubit q in position number i
        outcome += bit * 2**pos        # put it in slot pos of the outcome number
    return outcome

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

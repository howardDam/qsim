import numpy as np
from .state import num_qubits

def apply_gate(psi, U, qubits):
    n = num_qubits(psi)
    k = len(qubits)

    # checks
    if len(set(qubits)) != k:
        raise ValueError("repeated qubit")
    if any(q < 0 or q >= n for q in qubits):
        raise ValueError("qubit out of range")
    if U.shape != (2**k, 2**k):
        raise ValueError("gate size does not match number of qubits")

    tensor = psi.reshape([2] * n)
    gate = U.reshape([2] * (2 * k))                   # k output axes, then k input axes

    axes = [n - 1 - q for q in reversed(qubits)]      # state axes, in the gate's axis order

    out = np.tensordot(gate, tensor, axes=(list(range(k, 2 * k)), axes))
    out = np.moveaxis(out, list(range(k)), axes)      # put the k new axes back
    return out.reshape(-1)

def full_matrix(U, qubits, n):
    dim = 2**n
    M = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        e = np.zeros(dim, dtype=complex)
        e[col] = 1
        M[:, col] = apply_gate(e, U, qubits)
    return M

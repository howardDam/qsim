import numpy as np

def zero_state(n):
    if n < 0:
        raise ValueError("Number of qubits must be non-negative.")
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0 + 0.0j
    return state

def basis_state(bits):
    if isinstance(bits, str):
        bits = [int(ch) for ch in bits]
    if not bits or any(bit not in (0, 1) for bit in bits):
        raise ValueError("Bits must be a non-empty list of 0s and 1s.")
    n = len(bits)
    idx = int("".join(str(b) for b in bits), 2)
    state = np.zeros(2**n, dtype=complex)
    state[idx] = 1.0 + 0.0j
    return state

def probabilities(psi): 
    arr = np.asarray(psi, dtype=complex)
    return np.abs(arr) ** 2

def is_normalized(psi, tol=1e-10): 
    arr = np.asarray(psi, dtype=complex)
    norm = np.vdot(arr, arr).real
    return bool(np.isclose(norm, 1.0, atol=tol, rtol=0.0))

def num_qubits(psi): 
    arr = np.asarray(psi, dtype=complex)
    length = arr.size
    if length == 0 or (length & (length - 1)) != 0:
        raise ValueError("State vector length must be a power of 2.")
    return int(np.log2(length))

def equal_up_to_global_phase(a, b, tol=1e-9):
    vec_a = np.asarray(a, dtype=complex)
    vec_b = np.asarray(b, dtype=complex)
    if vec_a.shape != vec_b.shape:
        return False
    overlap = np.vdot(vec_b, vec_a)
    magnitude = np.abs(overlap)
    if magnitude < tol:
        return False
    phase = overlap / magnitude
    return bool(np.allclose(vec_a, phase * vec_b, atol=tol, rtol=0.0))

import numpy as np

def zero_state(n):
    if n < 0:
        raise ValueError("Number of qubits must be non-negative.")
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0 + 0.0j
    return state

def basis_state(bits): 
    if not bits or any(bit not in (0, 1) for bit in bits):
        raise ValueError("Bits must be a non-empty list of 0s and 1s.")
    n = len(bits)
    idx = int(bits, 2)
    vec = np.zeros(1 << n, dtype=complex)
    vec[idx] = 1.0 + 0.0j
    return vec 

def probabilities(psi): 
    arr = np.asarray(psi, dtype=complex)
    return np.abs(arr) ** 2

def is_normalized(psi, tol=1e-10): 
    arr = np.asarray(psi, dtype=complex)
    norm = np.vdot(arr, arr).real
    return bool(np.isclose(norm, 1.0, atol=tol, rtol=0.0))

def num_qubits(psi): raise NotImplementedError

def equal_up_to_global_phase(a, b, tol=1e-9): raise NotImplementedError

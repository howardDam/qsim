import numpy as np
I = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / np.sqrt(2)
S = np.array([[1, 0], [0, 1j]], dtype=complex)
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
ket0 = np.array([[1], [0]], dtype=complex)
ket1 = np.array([[0], [1]], dtype=complex)
def controlled(U):
    """Return the controlled version of a single-qubit gate U."""
    return np.kron(np.eye(2, dtype=complex), ket0 @ ket0.conj().T) + np.kron(U, ket1 @ ket1.conj().T)
CX = controlled(X)
CZ = controlled(Z)
SWAP = np.array([[1, 0, 0, 0],
                 [0, 0, 1, 0], [0, 1, 0, 0],
                 [0, 0, 0, 1]], dtype=complex)
CCX = np.eye(8, dtype=complex)
CCX[3, 3] = 0
CCX[3, 7] = 1
CCX[7, 3] = 1
CCX[7, 7] = 0
def rz(theta: float) -> np.ndarray:
    """Rotation around the Z-axis: exp(-i * theta/2 * Z)."""
    return np.array([
        [np.exp(-1j * theta / 2), 0],
        [0, np.exp(1j * theta / 2)],
    ], dtype=complex)


def ry(theta: float) -> np.ndarray:
    """Rotation around the Y-axis: exp(-i * theta/2 * Y)."""
    c = np.cos(theta / 2)
    s = np.sin(theta / 2)
    return np.array([
        [c, -s],
        [s, c],
    ], dtype=complex)
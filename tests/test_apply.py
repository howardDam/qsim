import numpy as np
import pytest
from conftest import random_state
from qsim import gates as g
from qsim import apply_gate, full_matrix, is_normalized


def kron_all(factors):
    """factors[0] is the LEFT-most (highest) qubit."""
    out = np.array([[1]], dtype=complex)
    for f in factors:
        out = np.kron(out, f)
    return out


@pytest.mark.parametrize("n,q", [(1, 0), (2, 0), (2, 1), (3, 0), (3, 1), (3, 2), (5, 3)])
def test_single_qubit_matches_kron(n, q, rng):
    psi = random_state(n, rng)
    factors = [g.I] * n
    factors[n - 1 - q] = g.H
    expected = kron_all(factors) @ psi
    assert np.allclose(apply_gate(psi, g.H, [q]), expected)


def test_basis_state_convention():
    psi = np.zeros(8, dtype=complex); psi[0] = 1
    assert np.argmax(np.abs(apply_gate(psi, g.X, [0]))) == 1
    assert np.argmax(np.abs(apply_gate(psi, g.X, [2]))) == 4


def test_cnot_adjacent_equals_hand_built_matrix(rng):
    psi = random_state(2, rng)
    assert np.allclose(apply_gate(psi, g.CX, [0, 1]), g.CX @ psi)


def test_cnot_order_matters(rng):
    psi = random_state(2, rng)
    a = apply_gate(psi, g.CX, [0, 1])
    b = apply_gate(psi, g.CX, [1, 0])
    assert not np.allclose(a, b)
    assert np.allclose(b, g.SWAP @ g.CX @ g.SWAP @ psi)


def test_nonadjacent_cnot(rng):
    for idx in range(8):
        e = np.zeros(8, dtype=complex); e[idx] = 1
        out = int(np.argmax(np.abs(apply_gate(e, g.CX, [0, 2]))))
        q0, q2 = idx & 1, (idx >> 2) & 1
        assert out == (idx & ~4) | ((q2 ^ q0) << 2)


@pytest.mark.parametrize("qubits", [[0, 1, 2], [2, 1, 0], [1, 3, 0], [4, 0, 2]])
def test_three_qubit_gate_any_order_is_unitary_and_norm_preserving(qubits, rng):
    psi = random_state(5, rng)
    assert is_normalized(apply_gate(psi, g.CCX, qubits))
    M = full_matrix(g.CCX, qubits, 5)
    assert np.allclose(M.conj().T @ M, np.eye(32))


def test_errors():
    psi = np.zeros(4, dtype=complex); psi[0] = 1
    with pytest.raises(ValueError):
        apply_gate(psi, g.CX, [0, 0])
    with pytest.raises(ValueError):
        apply_gate(psi, g.H, [2])
    with pytest.raises(ValueError):
        apply_gate(psi, g.CX, [0])
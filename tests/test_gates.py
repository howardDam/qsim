import numpy as np
import pytest
from qsim import gates as g

ALL = {
    "I": lambda: g.I, "X": lambda: g.X, "Y": lambda: g.Y, "Z": lambda: g.Z,
    "H": lambda: g.H, "S": lambda: g.S, "T": lambda: g.T,
    "CX": lambda: g.CX, "CZ": lambda: g.CZ, "SWAP": lambda: g.SWAP,
    "CCX": lambda: g.CCX,
    "rz": lambda: g.rz(0.7), "ry": lambda: g.ry(1.3),
}


@pytest.mark.parametrize("name", ALL)
def test_unitary(name):
    U = ALL[name]()
    assert np.allclose(U.conj().T @ U, np.eye(len(U)))


def test_identities():
    assert np.allclose(g.H @ g.H, g.I)
    assert np.allclose(g.H @ g.X @ g.H, g.Z)
    assert np.allclose(g.H @ g.Z @ g.H, g.X)
    assert np.allclose(g.S @ g.S, g.Z)
    assert np.allclose(g.T @ g.T, g.S)
    assert np.allclose(g.X @ g.Y, 1j * g.Z)


def test_cx_is_projector_sum():
    # little-endian: control = qubit 0 = RIGHT factor of np.kron
    P0 = np.diag([1, 0]).astype(complex)
    P1 = np.diag([0, 1]).astype(complex)
    expected = np.kron(g.I, P0) + np.kron(g.X, P1)
    assert np.allclose(g.CX, expected)


def test_cx_truth_table():
    # index = 2*target + control
    assert g.CX[3, 1] == 1 and g.CX[1, 3] == 1
    assert g.CX[0, 0] == 1 and g.CX[2, 2] == 1


def test_swap_equals_three_cnots_in_matrix_form():
    cx_ab = g.CX
    cx_ba = g.SWAP @ g.CX @ g.SWAP
    assert np.allclose(cx_ab @ cx_ba @ cx_ab, g.SWAP)


def test_ccx_flips_only_when_both_controls_set():
    # qubits [c1, c2, t]; index = 4*t + 2*c2 + c1
    for idx in range(8):
        c1, c2, t = idx & 1, (idx >> 1) & 1, idx >> 2
        out = int(np.argmax(np.abs(g.CCX[:, idx])))
        assert out == 4 * (t ^ (c1 & c2)) + 2 * c2 + c1
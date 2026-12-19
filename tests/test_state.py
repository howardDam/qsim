import numpy as np
import pytest
from qsim import (basis_state, equal_up_to_global_phase, is_normalized,
                  num_qubits, probabilities, zero_state)


def test_zero_state():
    psi = zero_state(3)
    assert psi.shape == (8,)
    assert np.iscomplexobj(psi)
    assert psi[0] == 1
    assert np.count_nonzero(psi) == 1


def test_basis_state_index_and_length():
    assert basis_state("011").shape == (8,)
    assert np.argmax(np.abs(basis_state("011"))) == 3
    assert np.allclose(basis_state("10"), [0, 0, 1, 0])   # qubit 1 = 1, qubit 0 = 0
    assert np.allclose(basis_state("000"), zero_state(3))


def test_probabilities():
    bell = np.array([1, 0, 0, 1], dtype=complex) / np.sqrt(2)
    p = probabilities(bell)
    assert np.allclose(p, [0.5, 0, 0, 0.5])
    assert not np.iscomplexobj(p)
    assert np.isclose(p.sum(), 1)
    assert np.allclose(probabilities(np.array([1j, 0])), [1, 0])   # |i|^2 = 1


def test_is_normalized():
    assert is_normalized(zero_state(2))
    assert is_normalized(np.array([1, 1j]) / np.sqrt(2))
    assert not is_normalized(2 * zero_state(2))
    assert not is_normalized(np.zeros(4, dtype=complex))


def test_num_qubits():
    assert num_qubits(np.zeros(2)) == 1
    assert num_qubits(np.zeros(8)) == 3
    assert num_qubits(np.zeros(1024)) == 10
    for bad in (3, 6, 12):
        with pytest.raises(ValueError):
            num_qubits(np.zeros(bad))


def test_equal_up_to_global_phase():
    v = np.array([0.6, 0.8j], dtype=complex)
    assert equal_up_to_global_phase(v, v)
    assert equal_up_to_global_phase(1j * v, v)
    assert equal_up_to_global_phase(np.exp(0.3j) * v, v)
    assert not equal_up_to_global_phase(np.array([0.6, -0.8j]), v)   # relative phase differs
    assert not equal_up_to_global_phase(np.array([0.8j, -0.6]), v)   # orthogonal
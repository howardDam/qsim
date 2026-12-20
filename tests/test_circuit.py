import numpy as np
from qsim import Circuit, gates as g, zero_state

s = 1 / np.sqrt(2)


def test_gate_methods_return_the_circuit_so_calls_chain():
    c = Circuit(2)
    assert c.h(0) is c
    assert c.h(0).cx(0, 1) is c


def test_empty_circuit_is_the_zero_state():
    assert np.allclose(Circuit(3).statevector(), zero_state(3))


def test_x_flips_the_right_qubit():
    # qubit 0 is the low bit: X on qubit 0 gives |001> = index 1
    psi = Circuit(3).x(0).statevector()
    assert np.isclose(psi[1], 1)
    psi = Circuit(3).x(2).statevector()
    assert np.isclose(psi[4], 1)


def test_bell_state():
    psi = Circuit(2).h(0).cx(0, 1).statevector()
    assert np.allclose(psi, [s, 0, 0, s])


def test_ghz_state():
    psi = Circuit(3).h(0).cx(0, 1).cx(1, 2).statevector()
    expected = np.zeros(8, dtype=complex)
    expected[0] = expected[7] = s
    assert np.allclose(psi, expected)


def test_gates_run_in_the_order_they_were_added():
    # X then H on |0>:  H|1> = (|0> - |1>)/sqrt2   (minus sign)
    a = Circuit(1).x(0).h(0).statevector()
    assert np.allclose(a, [s, -s])
    # H then X on |0>:  X|+> = |+>
    b = Circuit(1).h(0).x(0).statevector()
    assert np.allclose(b, [s, s])


def test_ops_are_recorded():
    c = Circuit(2).h(0).cx(0, 1)
    assert len(c.ops) == 2
    names = [op[0] for op in c.ops]
    assert names == ["h", "cx"]


def test_statevector_with_initial_state_does_not_modify_it():
    initial = np.array([0, 1], dtype=complex)        # |1>
    before = initial.copy()
    out = Circuit(1).h(0).statevector(initial)
    assert np.allclose(out, [s, -s])
    assert np.allclose(initial, before)


def test_unitary_of_single_h():
    assert np.allclose(Circuit(1).h(0).unitary(), g.H)


def test_unitary_of_bell_circuit_is_cx_times_h_on_qubit0():
    # first H on qubit 0, then CX(0,1):  U = CX @ (I ⊗ H)   (qubit 0 = right factor)
    expected = g.CX @ np.kron(g.I, g.H)
    assert np.allclose(Circuit(2).h(0).cx(0, 1).unitary(), expected)


def test_unitary_is_unitary():
    U = Circuit(3).h(0).cx(0, 1).t(2).ccx(0, 1, 2).swap(0, 2).unitary()
    assert np.allclose(U.conj().T @ U, np.eye(8))


def test_unitary_column_j_is_circuit_applied_to_basis_state_j():
    c = Circuit(2).h(1).cx(1, 0)
    U = c.unitary()
    for j in range(4):
        e = np.zeros(4, dtype=complex); e[j] = 1
        assert np.allclose(U[:, j], c.statevector(e))
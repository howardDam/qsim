import numpy as np
import pytest
from conftest import random_state
from qsim import (Circuit, marginal_probabilities, measure, sample_counts,
                  is_normalized)


def bell():
    return Circuit(2).h(0).cx(0, 1).statevector()


def test_marginals_of_bell():
    psi = bell()
    assert np.allclose(marginal_probabilities(psi, [0]), [0.5, 0.5])
    assert np.allclose(marginal_probabilities(psi, [0, 1]), [0.5, 0, 0, 0.5])


def test_marginal_matches_full_distribution_when_all_qubits_listed(rng):
    psi = random_state(3, rng)
    assert np.allclose(marginal_probabilities(psi, [0, 1, 2]), np.abs(psi) ** 2)


def test_marginal_qubit_order_is_respected(rng):
    psi = random_state(3, rng)
    p = marginal_probabilities(psi, [2, 0])   # bit0 <- qubit 2, bit1 <- qubit 0
    full = (np.abs(psi) ** 2).reshape(2, 2, 2)    # axes: q2, q1, q0
    for j in range(4):
        b_q2, b_q0 = j & 1, (j >> 1) & 1
        assert np.isclose(p[j], full[b_q2, :, b_q0].sum())


def test_measure_bell_collapses_partner(rng):
    for _ in range(20):
        outcome, post = measure(bell(), [0], rng)
        assert is_normalized(post)
        expected = np.zeros(4, dtype=complex)
        expected[3 if outcome else 0] = 1
        assert np.allclose(post, expected)


def test_partial_measurement_leaves_rest_in_correct_state(rng):
    psi = Circuit(2).h(1).statevector()
    outcome, post = measure(psi, [0], rng)
    assert outcome == 0
    assert np.allclose(post, psi)


def test_measure_statistics(rng):
    psi = Circuit(1).ry(2 * np.arcsin(np.sqrt(0.3)), 0).statevector()  # P(1)=0.3
    ones = sum(measure(psi, [0], rng)[0] for _ in range(4000))
    assert abs(ones / 4000 - 0.3) < 0.03


def test_sample_counts_bitstring_convention(rng):
    psi = Circuit(3).x(0).statevector()
    assert sample_counts(psi, 10, rng) == {"001": 10}
    psi = Circuit(3).x(2).statevector()
    assert sample_counts(psi, 10, rng) == {"100": 10}
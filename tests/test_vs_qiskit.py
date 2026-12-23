import numpy as np
import pytest

qiskit = pytest.importorskip("qiskit")
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from qsim import Circuit

ONE = ["h", "x", "y", "z", "s", "t"]
ROT = ["rz", "ry"]
TWO = ["cx", "cz", "swap"]


def random_pair(n, depth, rng):
    mine, theirs = Circuit(n), QuantumCircuit(n)
    for _ in range(depth):
        kinds = ["one", "rot"] + (["two"] if n >= 2 else []) + (["three"] if n >= 3 else [])
        kind = rng.choice(kinds)
        if kind == "one":
            name, q = rng.choice(ONE), int(rng.integers(n))
            getattr(mine, name)(q); getattr(theirs, name)(q)
        elif kind == "rot":
            name, q, th = rng.choice(ROT), int(rng.integers(n)), float(rng.uniform(0, 2 * np.pi))
            getattr(mine, name)(th, q); getattr(theirs, name)(th, q)
        elif kind == "two":
            name = rng.choice(TWO)
            a, b = (int(v) for v in rng.choice(n, size=2, replace=False))
            getattr(mine, name)(a, b); getattr(theirs, name)(a, b)
        else:
            a, b, c = (int(v) for v in rng.choice(n, size=3, replace=False))
            mine.ccx(a, b, c); theirs.ccx(a, b, c)
    return mine, theirs


@pytest.mark.parametrize("n", [1, 2, 3, 4, 6])
@pytest.mark.parametrize("seed", range(5))
def test_statevector_matches_qiskit(n, seed):
    rng = np.random.default_rng(seed)
    mine, theirs = random_pair(n, depth=25, rng=rng)
    assert np.allclose(mine.statevector(), Statevector(theirs).data, atol=1e-10)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_unitary_matches_qiskit(n):
    rng = np.random.default_rng(100 + n)
    mine, theirs = random_pair(n, depth=15, rng=rng)
    assert np.allclose(mine.unitary(), Operator(theirs).data, atol=1e-10)


def test_counts_agree_with_aer_on_ghz():
    pytest.importorskip("qiskit_aer")
    from qiskit_aer import AerSimulator

    n, shots = 4, 4000
    mine = Circuit(n).h(0)
    qc = QuantumCircuit(n, n); qc.h(0)
    for i in range(n - 1):
        mine.cx(i, i + 1); qc.cx(i, i + 1)
    qc.measure(range(n), range(n))
    theirs = AerSimulator().run(qc, shots=shots, seed_simulator=7).result().get_counts()
    ours = mine.counts(shots, np.random.default_rng(7))
    assert set(ours) == set(theirs) == {"0000", "1111"}
    for key in ours:
        assert abs(ours[key] - theirs[key]) < 0.06 * shots
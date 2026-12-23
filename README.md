# qsim

A statevector quantum circuit simulator in Python and numpy. It keeps all 2**n amplitudes of an n-qubit state in memory and checks its results against Qiskit.

This is my first quantum computing project. It needs only what Lessons 1 to 3 of Watrous's *Understanding Quantum Information and Computation* cover: tensor products, circuits and measurement.

## What it does

- Gates: H, X, Y, Z, S, T, Rz, Ry, CX, CZ, SWAP and CCX.
- Circuits are built with chained calls, for example `Circuit(2).h(0).cx(0, 1)`.
- A circuit gives back its final statevector or its full unitary matrix.
- `measure` measures any subset of qubits and collapses the state. `sample_counts` samples bitstrings from the whole register.
- `examples/03_teleportation.py` teleports a random state using a measurement and classical corrections.

## Setup

You need [uv](https://docs.astral.sh/uv/). From the project folder:

```bash
uv sync
```

## Running the tests

```bash
uv run pytest -q
```

The tests in `tests/test_vs_qiskit.py` build random circuits in both qsim and Qiskit and compare the statevectors and unitaries. They take about 15 seconds on my machine because Qiskit is slow to import.

## Running the examples

```bash
PYTHONPATH=src uv run python examples/01_bell.py
PYTHONPATH=src uv run python examples/02_ghz_scaling.py
PYTHONPATH=src uv run python examples/03_teleportation.py
```

## Layout

```
src/qsim/    gates.py  state.py  apply.py  circuit.py  measure.py
tests/       one test file per module, plus the comparison with Qiskit
examples/    Bell state, GHZ scaling, teleportation
notes/       log.md, a diary of bugs and open questions
```

## Conventions

- Little-endian, the same as Qiskit. Qubit 0 is the least significant bit of the index, and bitstrings print with the highest qubit on the left.
- For a gate on `[q0, q1, ...]`, `q0` is the low bit of the gate's matrix index. CNOT takes `[control, target]`, so the control is the low bit of its 4x4 matrix.
- States are complex numpy vectors of length 2**n.

## How applying a gate works

Multiplying a gate with the whole state would need a 2**n by 2**n matrix, which is mostly zeros. Instead, `apply_gate` uses the fact that a gate on k qubits only mixes amplitudes whose indices differ in the bits of those qubits. It splits the state into groups of 2**k such amplitudes and multiplies each group by the small gate matrix. The result is the same as the big matrix product, which the tests confirm with `np.kron` on small cases.

## Limits

- Memory grows as 16 * 2**n bytes, so 30 qubits would need 16 GiB.
- There is no noise and there are no density matrices.
- Measurement is a standalone function. A `Circuit` object cannot hold a measurement in the middle of its gate list.

## What I learned

Qubit order caused most of the confusion. With qubit 0 as the lowest bit, the control of a CNOT is the low bit of its matrix, and `np.kron` lists the qubits in the opposite order from how Qiskit prints them. The comparison with Qiskit only passed once I kept that straight.

The idea behind `apply_gate` is that a single-qubit gate mixes amplitudes in pairs. The two amplitudes in a pair differ only in that qubit's bit, so the full matrix never has to exist. I understood that idea well before I understood the numpy calls that carry it out.

Writing the tests before the code gave each step a clear finish line, and a git branch per step made it easy to see what had changed when something broke.
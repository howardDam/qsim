"""Quantum teleportation on our own simulator.

Qubits:  q0 = Alice's message,  q1 = Alice's half of a Bell pair,  q2 = Bob's half.
Goal:    after the protocol, q2 holds the state that q0 started with.
"""
import numpy as np
from qsim import Circuit, apply_gate, gates, measure

rng = np.random.default_rng(42)          # fixed seed: same output every run

for trial in range(6):
    # 1. A random message state on q0:  ry(theta) then rz(phi) applied to |0>
    theta = rng.uniform(0, np.pi)
    phi = rng.uniform(0, 2 * np.pi)
    message = Circuit(3).ry(theta, 0).rz(phi, 0).statevector()   # 3-qubit state
    target = Circuit(1).ry(theta, 0).rz(phi, 0).statevector()    # the same state alone

    # 2. Make a Bell pair between q1 and q2, then Alice's operations on q0, q1
    psi = (Circuit(3)
           .h(1).cx(1, 2)       # Bell pair on q1, q2
           .cx(0, 1).h(0)       # Alice: CNOT(q0 -> q1), then H on q0
           .statevector(message))

    # 3. Alice measures q0 and q1.  outcome bit 0 <- q0, bit 1 <- q1
    outcome, psi = measure(psi, [0, 1], rng)
    m0 = outcome % 2             # result for q0
    m1 = outcome // 2            # result for q1

    # 4. Bob fixes his qubit using the two classical bits
    if m1 == 1:
        psi = apply_gate(psi, gates.X, [2])
    if m0 == 1:
        psi = apply_gate(psi, gates.Z, [2])

    # 5. Read Bob's qubit.  After measuring, q0 and q1 are fixed at (m0, m1),
    #    so psi is a product state; take the entries where q1=m1 and q0=m0.
    cube = psi.reshape(2, 2, 2)          # cube[q2, q1, q0]
    bob = cube[:, m1, m0]                # the two amplitudes of q2

    fidelity = abs(np.vdot(target, bob)) ** 2
    print(f"trial {trial}: m0={m0} m1={m1}   fidelity = {fidelity:.12f}")
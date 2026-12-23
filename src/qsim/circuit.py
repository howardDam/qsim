import numpy as np
from . import gates
from .apply import apply_gate
from .measure import sample_counts
from .state import zero_state

class Circuit:
    def __init__(self, n):
        self.n = n # number of qubits
        self.ops = [] # the list of gates added so far, empty at the beginning

    def add(self, name, U, qubits):
        # Name: the name of the gate, e.g. "H", "X", "CNOT"
        # U: the gate matrix
        # qubits: the list of qubits the gate acts on
        self.ops.append((name, np.asarray(U, dtype=complex), qubits))
        return self

    def h(self, q):   return self.add("h", gates.H, [q])
    def x(self, q):   return self.add("x", gates.X, [q])
    def y(self, q):   return self.add("y", gates.Y, [q])
    def z(self, q):   return self.add("z", gates.Z, [q])
    def s(self, q):   return self.add("s", gates.S, [q])
    def t(self, q):   return self.add("t", gates.T, [q])
    def rz(self, theta, q): return self.add("rz", gates.rz(theta), [q])
    def ry(self, theta, q): return self.add("ry", gates.ry(theta), [q])
    def cx(self, c, t):     return self.add("cx", gates.CX, [c, t])
    def cz(self, c, t):     return self.add("cz", gates.CZ, [c, t])
    def swap(self, a, b):   return self.add("swap", gates.SWAP, [a, b])
    def ccx(self, c1, c2, t): return self.add("ccx", gates.CCX, [c1, c2, t])

    def statevector(self, initial=None):
        psi = zero_state(self.n) if initial is None else initial.copy()
        for name, U, qubits in self.ops:
            psi = apply_gate(psi, U, qubits)
        return psi

    def unitary(self):
        dim = 2**self.n
        cols = []
        for j in range(dim):
            e = np.zeros(dim, dtype=complex)
            e[j] = 1
            cols.append(self.statevector(e))
        return np.array(cols).T

    def counts(self, shots=1024, rng=None):
        return sample_counts(self.statevector(), shots, rng)
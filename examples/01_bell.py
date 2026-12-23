import numpy as np
from qsim import Circuit

c = Circuit(2).h(0).cx(0, 1)
print("statevector:", np.round(c.statevector(), 4))      # [0.7071 0 0 0.7071]
print("counts     :", c.counts(1000, np.random.default_rng(0)))
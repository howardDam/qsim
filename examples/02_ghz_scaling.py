import time
from qsim import Circuit

for n in range(10, 23, 2):
    c = Circuit(n).h(0)
    for i in range(n - 1):
        c.cx(i, i + 1)
    t0 = time.perf_counter()
    psi = c.statevector()
    print(f"n={n:2d}  {1e3*(time.perf_counter()-t0):9.1f} ms  {psi.nbytes/2**20:8.2f} MiB")
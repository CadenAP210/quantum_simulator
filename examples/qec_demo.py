"""A tour of the error-correction tools. Run with: python examples/qec_demo.py"""

import numpy as np

from quantum_simulator import Tableau, codes, gates, noise
from quantum_simulator import surface as sf

rng = np.random.default_rng(7)

steane = codes.steane_code()
print("Steane code: an X error on qubit 4 is found and undone")
damaged = noise.apply_pauli_string(steane.encode(0.6, 0.8j), "IIIIXII")
syn, fix, _ = steane.correct(damaged, rng)
print("   syndrome", syn, "-> correction", fix)

U = gates.U(0.7, 1.9, -0.4)
print("A random rotation on qubit 2 is corrected too: fidelity",
      round(steane.run(0.6, 0.8j, unitary=(2, U), rng=rng), 12))

shor = codes.shor_code()
p = 0.05
print(f"Logical error rate at p = {p} (depolarizing):")
print(f"   Shor   exact {shor.exact_logical_error_rate(p):.4f}")
print(f"   Steane exact {steane.exact_logical_error_rate(p):.4f}")

print("A 100-qubit GHZ state on the stabilizer tableau:")
t = Tableau(100, rng=rng).h(0)
for q in range(1, 100):
    t.cnot(q - 1, q)
print("   all qubits agree:", len({t.measure(q)[0] for q in range(100)}) == 1)

print("Surface code, bit flips at p = 5%, union-find decoding:")
for d in (3, 5, 7, 9):
    print(f"   d = {d}: logical error rate {sf.code_capacity(d, 0.05, 5000, rng):.4f}")

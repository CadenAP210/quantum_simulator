"""A tour of the simulator. Run with: python examples/demo.py"""

import numpy as np

from quantum_simulator import Circuit, algorithms as alg, qml
from quantum_simulator import simulator as sim

rng = np.random.default_rng(42)

print("Bell state counts:")
print("  ", Circuit(2).h(0).cnot(0, 1).measure(shots=1000, rng=rng))

print("GHZ state counts:")
print("  ", Circuit(3).h(0).cnot(0, 1).cnot(1, 2).measure(shots=1000, rng=rng))

print("Grover search for |101> among 8 items:")
print("  ", alg.grovers(3, target=0b101, shots=1000, rng=rng))

print("Deutsch-Jozsa on 3-bit functions:")
print("   f(x) = 1        ->", alg.deutsch_jozsa(alg.make_oracle(lambda x: 1, 3)))
print("   f(x) = parity   ->", alg.deutsch_jozsa(alg.make_oracle(lambda x: bin(x).count("1") % 2, 3)))

psi = np.array([0.6, 0.8j])
out = alg.teleport(np.kron(psi, sim.zero_state(2)), rng=rng).reshape(4, 2)
received = out[np.argmax(np.linalg.norm(out, axis=1))]
print("Teleportation fidelity:", round(abs(np.vdot(psi, received)) ** 2, 6))

print("QFT of |001> (amplitudes):")
print("  ", np.round(alg.qft(sim.basis_state("001"), 3), 3))

X = np.array([[0.1, 0.5], [-0.3, 0.9], [0.7, -0.2]])
print("Quantum kernel matrix:")
print(np.round(qml.kernel_matrix(X), 3))

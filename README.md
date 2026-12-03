# Quantum Simulator

A small state-vector quantum computer simulator written from scratch in Python with NumPy.
It covers the core gates, a circuit builder, measurement, a few textbook algorithms
(teleportation, Deutsch–Jozsa, Grover's search, the quantum Fourier transform), and some
quantum machine learning building blocks.

## Installation

```bash
git clone https://github.com/CadenAP210/quantum_simulator.git
cd quantum_simulator
pip install -e ".[dev]"
```

## Quick start

```python
from quantum_simulator import Circuit

# Bell state: (|00> + |11>) / sqrt(2)
qc = Circuit(2).h(0).cnot(0, 1)
print(qc.run())                # state vector
print(qc.measure(shots=1000))  # {'00': ~500, '11': ~500}
```

Run the full tour with `python examples/demo.py`.

## Features

| Module | Contents |
| --- | --- |
| `gates` | `I, H, X, Y, Z, S, T`, `Rx, Ry, Rz, U, phase`, `CNOT, CZ, SWAP, CCX`, and `controlled(gate)` to add a control to any gate |
| `simulator` | `zero_state`, `basis_state`, `apply_gate`, `apply_two_qubit_gate`, `apply_multi_qubit_gate`, `measure_all`, `measure_qubit`, `probabilities` |
| `circuits` | The `Circuit` builder: chainable gate methods, parameterized rotations, `run()` and `measure()` |
| `algorithms` | `teleport`, `deutsch_jozsa` + `make_oracle`, `grovers`, `qft` |
| `qml` | Angle-encoding `feature_map`, `quantum_kernel`, `kernel_matrix`, a layered `pqc` ansatz, `expectation_z`, `parameter_shift_gradient` |

### Examples

```python
import numpy as np
from quantum_simulator import Circuit, algorithms as alg, qml

# Grover's search for item 5 among 8
alg.grovers(3, target=5)            # '101' is measured ~94% of the time

# Deutsch–Jozsa on a 3-bit function
oracle = alg.make_oracle(lambda x: x & 1, n=3)
alg.deutsch_jozsa(oracle)           # 'balanced'

# Parameterized circuit: angles are filled in at run time
qc = Circuit(2).ry(0).ry(1).cnot(0, 1)
state = qc.run(params=[0.3, 1.2])

# Gradient of a variational cost using the parameter-shift rule
cost = lambda p: qml.expectation_z(qml.pqc(p, n=2, d=2), qubit=1)
qml.parameter_shift_gradient(cost, np.zeros(4))
```

## Conventions

- **Qubit ordering:** qubit 0 is the most significant (leftmost) bit. In a 3-qubit
  register, `|100>` means qubit 0 is `1`, and `measure_all` returns bitstrings in that order.
- **Multi-qubit gates** are written in the basis of the qubits in the order you pass them.
  `apply_two_qubit_gate(state, CNOT, control, target)` works for any pair of qubits,
  adjacent or not, in either order.
- Gates are applied by reshaping the state into an `n`-dimensional tensor and contracting
  only the axes involved, so the full `2^n × 2^n` operator is never built.

## How it works

An `n`-qubit state is a vector of `2^n` complex amplitudes. To apply a `k`-qubit gate, the
simulator reshapes the vector into a `2 × 2 × … × 2` tensor, uses `np.tensordot` to
contract the gate with the `k` target axes, and moves the axes back into place. Measuring
samples from `|amplitude|^2`. Measuring a single qubit zeroes out the amplitudes that
disagree with the outcome and renormalizes what is left.

## Testing

```bash
pytest
```

The tests compare gate application against a brute-force reference operator, check the
QFT against the exact discrete Fourier transform matrix, and check that teleportation,
Deutsch–Jozsa, Grover's search and the QML utilities give the expected results.

## Project layout

```
quantum_simulator/
├── quantum_simulator/   # the package
│   ├── gates.py
│   ├── simulator.py
│   ├── circuits.py
│   ├── algorithms.py
│   └── qml.py
├── tests/
├── examples/demo.py
└── pyproject.toml
```

## License

MIT. See [LICENSE](LICENSE).

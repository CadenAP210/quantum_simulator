# Quantum Simulator

A small state-vector quantum computer simulator written from scratch in Python with NumPy.
It covers the core gates, a circuit builder, measurement, a few textbook algorithms
(teleportation, Deutsch–Jozsa, Grover's search, the quantum Fourier transform), and some
quantum machine learning building blocks.

It also does quantum error correction: noise channels, the Shor and Steane codes as real
ancilla circuits, a stabilizer-tableau simulator for circuits too big for state vectors, and
the surface code with a union-find decoder and its threshold. See
[Quantum error correction](#quantum-error-correction).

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

Run the full tour with `python examples/demo.py`, and the error-correction tour with
`python examples/qec_demo.py`.

## Features

| Module | Contents |
| --- | --- |
| `gates` | `I, H, X, Y, Z, S, T`, `Rx, Ry, Rz, U, phase`, `CNOT, CZ, SWAP, CCX`, and `controlled(gate)` to add a control to any gate |
| `simulator` | `zero_state`, `basis_state`, `apply_gate`, `apply_two_qubit_gate`, `apply_multi_qubit_gate`, `measure_all`, `measure_qubit`, `probabilities` |
| `circuits` | The `Circuit` builder: chainable gate methods, parameterized rotations, `run()` and `measure()` |
| `algorithms` | `teleport`, `deutsch_jozsa` + `make_oracle`, `grovers`, `qft` |
| `qml` | Angle-encoding `feature_map`, `quantum_kernel`, `kernel_matrix`, a layered `pqc` ansatz, `expectation_z`, `parameter_shift_gradient` |
| `noise` | Depolarizing, bit-flip and phase-flip channels, sampled one Pauli trajectory at a time |
| `codes` | `StabilizerCode` with ancilla syndrome circuits and a lookup decoder; `bit_flip_code`, `phase_flip_code`, `shor_code`, `steane_code`; exact and Monte Carlo logical error rates |
| `stabilizer` | `Tableau`, the Aaronson–Gottesman stabilizer simulator: H, S, CNOT, CZ, Paulis, measurement, expectation values |
| `surface` | `RotatedSurfaceCode`, a union-find decoder, an exact lookup decoder for d = 3, code-capacity and phenomenological noise, and the syndrome circuit on the tableau |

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

## Quantum error correction

Real qubits pick up errors. Error correction spreads one *logical* qubit over many physical
ones, keeps measuring parity checks (stabilizers) that reveal where errors happened without
revealing the stored state, and undoes the damage. Everything below is reproduced by
`python examples/qec_experiments.py` (about 3 minutes), which writes `results/qec.json` and
`results/thresholds.png`.

### Small codes, run as circuits

`codes.py` builds each code from its stabilizers, prepares the encoded state, measures every
stabilizer with an ancilla qubit (H, controlled-Pauli onto the data, H, measure), looks up the
lightest correction for that syndrome and applies it, all on the state-vector simulator.

```python
from quantum_simulator import codes, gates

steane = codes.steane_code()
steane.run(0.6, 0.8j, error="IIIIXII")                  # fidelity after correction: 1.0
steane.run(0.6, 0.8j, unitary=(2, gates.U(0.7, 1.9, -0.4)))  # any rotation on one qubit: 1.0
steane.exact_logical_error_rate(0.05)                   # 0.0344
```

| Code | Qubits | Logical error rate at p = 5% (depolarizing) | Circuit Monte Carlo (4000 shots) |
|---|---|---|---|
| 3-qubit bit flip (bit flips only) | 3 | 0.00725 = 3p² − 2p³ | 0.00925 |
| Shor [[9,1,3]] | 9 | 0.0281 | 0.0310 |
| Steane [[7,1,3]] | 7 | 0.0344 | 0.0298 |

- Shor and Steane correct every single-qubit X, Y and Z, and also random continuous
  rotations: measuring the syndrome collapses the rotation onto one Pauli, which the decoder
  then fixes. This is why fixing three discrete errors is enough.
- The exact rate comes from enumerating all 4ⁿ Pauli errors. For every weight-1 and weight-2
  error (561 in total) the full circuit fails exactly when that bookkeeping says it should,
  and the Monte Carlo agrees with the exact rate to within 1.6 standard deviations at every p.
- Shor does slightly better than Steane even though both have distance 3: it is degenerate
  (two Z errors in one block cancel to a stabilizer), so only 117 weight-2 errors defeat it
  against Steane's 147.

### Stabilizer simulation

State vectors double in size with every qubit. Circuits made only of H, S, CNOT and
measurements (Clifford circuits, which is what syndrome extraction is) can be tracked with
the Aaronson–Gottesman tableau instead: a 2n × 2n bit matrix, so hundreds of qubits are
cheap. `Tableau` matched the state-vector simulator on 300 random Clifford circuits with
measurements (0 mismatches), and the tests prepare a 200-qubit GHZ state.

### The surface code

The rotated surface code puts d × d data qubits on a grid with four-qubit checks on the
faces. A chain of errors only causes a logical error if it stretches all the way across, so a
bigger grid protects better, as long as the physical error rate is below a *threshold*.

Decoding uses union-find (Delfosse & Nickerson, 2017): grow clusters around the flipped
checks until each can be neutralized, then peel a spanning tree to pick the correction.

- **Guaranteed correction:** every pattern of up to (d − 1)/2 bit flips is corrected, checked
  exhaustively for d = 3, 5 and 7 (up to 3 flips among 49 qubits at d = 7).
- **Not optimal:** at d = 3 union-find gets 24 of the 36 two-flip errors wrong; a perfect
  minimum-weight lookup decoder gets 18 wrong.
- **As a circuit:** the d = 3 code with one ancilla per check is 17 qubits, run on the
  tableau. All 27 single-qubit errors give the predicted syndrome and the memory survives,
  and 300 random multi-qubit errors at d = 3 and 5 agree with the classical decoder.

![Threshold curves](results/thresholds.png)

| Noise model | What goes wrong | Where the curves cross | Union-find in the literature |
|---|---|---|---|
| Code capacity | bit flips on data, perfect checks | about 9–9.5% for d = 9 to 13 | 9.9% |
| Phenomenological | bit flips on data and wrong check results, d rounds | about 2.2% | 2.6% |

Below threshold the gain is real: at p = 3% (perfect checks, 100,000 shots) the logical error
rate falls from 1.8 × 10⁻² at d = 3 to 2.1 × 10⁻³ at d = 9. The crossings drift with size
(the d = 5 and 7 code-capacity curves nearly coincide below 8%, so their crossing at 7% is
noise), and the phenomenological estimate sits a little under the published value, which was
measured on much larger codes. These are small codes and modest shot counts, so treat the
thresholds as approximate.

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
Deutsch–Jozsa, Grover's search and the QML utilities give the expected results. The
error-correction tests check the tableau against the state-vector simulator on random
Clifford circuits, check that the Shor and Steane circuits correct every single-qubit error
(including random rotations), and check that union-find corrects every surface-code error
of weight up to (d − 1)/2 for d = 3, 5 and 7. The 98 tests take under 10 seconds.

## Project layout

```
quantum_simulator/
├── quantum_simulator/   # the package
│   ├── gates.py
│   ├── simulator.py
│   ├── circuits.py
│   ├── algorithms.py
│   ├── qml.py
│   ├── noise.py         # Pauli noise channels
│   ├── codes.py         # Shor, Steane and 3-qubit codes as circuits
│   ├── stabilizer.py    # Aaronson–Gottesman tableau simulator
│   └── surface.py       # rotated surface code, union-find decoder
├── tests/
├── examples/
│   ├── demo.py
│   ├── qec_demo.py
│   └── qec_experiments.py   # writes results/qec.json and results/thresholds.png
├── results/
└── pyproject.toml
```

## License

MIT. See [LICENSE](LICENSE).

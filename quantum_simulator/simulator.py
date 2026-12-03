"""State-vector simulation primitives.

Conventions
-----------
* An ``n``-qubit state is a complex vector of length ``2**n``.
* Qubit 0 is the *most significant* bit, so basis index ``i`` corresponds to
  the bitstring ``np.binary_repr(i, n)`` read left to right as qubits
  ``0, 1, ..., n-1``. For example, in a 3-qubit register ``|100>`` means
  qubit 0 is 1.
* A multi-qubit gate acting on ``qubits=(a, b, ...)`` is written in the basis
  ``|a b ...>``, with ``a`` the most significant. This is why
  ``apply_two_qubit_gate(state, CNOT, control, target, n)`` works for any
  pair of qubits, whatever their order and however far apart they are.
"""

import numpy as np


def num_qubits(state):
    """Return the number of qubits in ``state``, checking it is a power of 2."""
    n = int(np.log2(len(state)))
    if 2**n != len(state):
        raise ValueError(f"State length {len(state)} is not a power of 2")
    return n


def zero_state(n):
    """Return the ``n``-qubit state ``|00...0>``."""
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    return state


def basis_state(bits):
    """Return the computational basis state for a bitstring such as ``"101"``."""
    state = np.zeros(2 ** len(bits), dtype=complex)
    state[int(bits, 2)] = 1.0
    return state


def apply_multi_qubit_gate(state, gate, qubits, n=None):
    """Apply a ``2**k x 2**k`` gate to the ``k`` qubits listed in ``qubits``.

    The gate is applied by reshaping the state into an ``n``-dimensional
    tensor and contracting only the affected axes, so the full
    ``2**n x 2**n`` operator is never built.
    """
    if n is None:
        n = num_qubits(state)
    qubits = list(qubits)
    k = len(qubits)
    if len(set(qubits)) != k:
        raise ValueError(f"Gate qubits must be distinct, got {qubits}")
    if any(q < 0 or q >= n for q in qubits):
        raise ValueError(f"Qubit index out of range for {n} qubits: {qubits}")
    gate = np.asarray(gate, dtype=complex)
    if gate.shape != (2**k, 2**k):
        raise ValueError(f"Gate shape {gate.shape} does not match {k} qubit(s)")

    psi = np.asarray(state, dtype=complex).reshape([2] * n)
    g = gate.reshape([2] * (2 * k))
    # Contract the gate's input indices with the target axes of the state.
    psi = np.tensordot(g, psi, axes=(list(range(k, 2 * k)), qubits))
    # tensordot puts the gate's output axes first; move them back into place.
    psi = np.moveaxis(psi, list(range(k)), qubits)
    return psi.reshape(2**n)


def apply_gate(state, gate, target, n=None):
    """Apply a single-qubit gate to qubit ``target``."""
    return apply_multi_qubit_gate(state, gate, [target], n)


def apply_two_qubit_gate(state, gate_matrix, control, target, n=None):
    """Apply a two-qubit gate written in the ``|control target>`` basis."""
    return apply_multi_qubit_gate(state, gate_matrix, [control, target], n)


def probabilities(state):
    """Return the measurement probabilities of every basis state."""
    probs = np.abs(state) ** 2
    return probs / probs.sum()


def measure_all(state, shots, rng=None):
    """Sample ``shots`` measurements of every qubit.

    Returns a dict that maps bitstrings to counts, e.g. ``{"00": 512, "11": 488}``.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = num_qubits(state)
    indices = rng.choice(2**n, size=shots, p=probabilities(state))
    counts = {}
    for i in indices:
        key = np.binary_repr(i, width=n)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def measure_qubit(state, qubit, rng=None):
    """Measure one qubit and collapse the state.

    Returns ``(outcome, post_measurement_state)``. The input array is not
    modified.
    """
    rng = np.random.default_rng() if rng is None else rng
    n = num_qubits(state)
    bits = (np.arange(len(state)) >> (n - 1 - qubit)) & 1
    probs = np.abs(state) ** 2
    p_one = probs[bits == 1].sum() / probs.sum()
    outcome = int(rng.random() < p_one)

    new_state = np.where(bits == outcome, state, 0).astype(complex)
    new_state /= np.linalg.norm(new_state)
    return outcome, new_state

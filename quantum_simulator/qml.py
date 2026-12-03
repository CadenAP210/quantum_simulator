"""Quantum machine learning building blocks: kernels and variational circuits."""

import numpy as np

from . import gates
from . import simulator as sim


def feature_map(x):
    """Encode a feature vector ``x`` (values in ``[-1, 1]``), one qubit per feature.

    Each qubit ``i`` is rotated by ``Ry(arcsin(x[i]))``.
    """
    x = np.asarray(x, dtype=float)
    if np.any(np.abs(x) > 1):
        raise ValueError("feature_map expects features scaled to [-1, 1]")
    n = len(x)
    state = sim.zero_state(n)
    for i, xi in enumerate(x):
        state = sim.apply_gate(state, gates.Ry(np.arcsin(xi)), i, n)
    return state


def quantum_kernel(x, y):
    """Fidelity kernel ``|<phi(x)|phi(y)>|^2``."""
    return np.abs(np.vdot(feature_map(x), feature_map(y))) ** 2


def kernel_matrix(X):
    """Gram matrix of :func:`quantum_kernel` over the rows of ``X``."""
    states = [feature_map(x) for x in X]
    m = len(states)
    K = np.empty((m, m))
    for i in range(m):
        for j in range(i, m):
            K[i, j] = K[j, i] = np.abs(np.vdot(states[i], states[j])) ** 2
    return K


def pqc(params, n, d):
    """Hardware-efficient ansatz: ``d`` layers of ``Ry`` rotations then a CNOT chain.

    Expects ``len(params) == n * d``.
    """
    if len(params) != n * d:
        raise ValueError(f"Expected {n * d} parameters, got {len(params)}")
    state = sim.zero_state(n)
    for layer in range(d):
        for q in range(n):
            state = sim.apply_gate(state, gates.Ry(params[layer * n + q]), q, n)
        for q in range(n - 1):
            state = sim.apply_two_qubit_gate(state, gates.CNOT, q, q + 1, n)
    return state


def expectation_z(state, qubit):
    """Expectation value ``<Z>`` of one qubit, in ``[-1, 1]``."""
    n = sim.num_qubits(state)
    bits = (np.arange(len(state)) >> (n - 1 - qubit)) & 1
    signs = 1 - 2 * bits  # +1 for |0>, -1 for |1>
    return float(np.sum(signs * np.abs(state) ** 2))


def parameter_shift_gradient(cost_fn, params, shift=np.pi / 2):
    """Gradient of ``cost_fn(params)`` by the parameter-shift rule.

    Exact for costs built from expectation values of circuits whose
    parameters enter through Pauli rotations (``Rx``, ``Ry``, ``Rz``).
    """
    params = np.asarray(params, dtype=float)
    grad = np.zeros_like(params)
    for i in range(len(params)):
        plus, minus = params.copy(), params.copy()
        plus[i] += shift
        minus[i] -= shift
        grad[i] = (cost_fn(plus) - cost_fn(minus)) / (2 * np.sin(shift))
    return grad

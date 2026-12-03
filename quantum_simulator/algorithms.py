"""Textbook quantum algorithms built on the simulator."""

import numpy as np

from . import gates
from . import simulator as sim
from .circuits import Circuit


def teleport(state, rng=None):
    """Teleport qubit 0 of a 3-qubit ``state`` onto qubit 2.

    ``state`` should be ``|psi> (x) |00>``. Returns the 3-qubit state after
    measurement and correction; qubit 2 then holds ``|psi>``.
    """
    qc = Circuit(3)
    qc.h(1)
    qc.cnot(1, 2)  # Bell pair between qubits 1 and 2
    qc.cnot(0, 1)
    qc.h(0)
    state = qc.run(initial_state=state)

    m0, state = sim.measure_qubit(state, 0, rng=rng)
    m1, state = sim.measure_qubit(state, 1, rng=rng)
    if m1 == 1:
        state = sim.apply_gate(state, gates.X, 2, 3)
    if m0 == 1:
        state = sim.apply_gate(state, gates.Z, 2, 3)
    return state


def make_oracle(f, n):
    """Build the oracle ``U_f |x>|y> = |x>|y XOR f(x)>`` for ``f: {0,1}^n -> {0,1}``.

    ``f`` receives ``x`` as an integer in ``range(2**n)``.
    """
    dim = 2 ** (n + 1)
    oracle = np.zeros((dim, dim), dtype=complex)
    for x in range(2**n):
        for y in (0, 1):
            oracle[(x << 1) | (y ^ f(x)), (x << 1) | y] = 1
    return oracle


def deutsch_jozsa(oracle):
    """Decide whether the function behind ``oracle`` is constant or balanced.

    ``oracle`` is a ``2**(n+1)`` square matrix (see :func:`make_oracle`) acting
    on ``n`` input qubits followed by one ancilla. Returns ``"constant"`` or
    ``"balanced"``.
    """
    n = int(np.log2(oracle.shape[0])) - 1
    state = sim.basis_state("0" * n + "1")
    for q in range(n + 1):
        state = sim.apply_gate(state, gates.H, q, n + 1)
    state = sim.apply_multi_qubit_gate(state, oracle, range(n + 1), n + 1)
    for q in range(n):
        state = sim.apply_gate(state, gates.H, q, n + 1)

    # The inputs read all zeros with probability exactly 1 (constant) or 0 (balanced).
    p_all_zero = np.sum(np.abs(state[:2]) ** 2)
    return "constant" if p_all_zero > 0.5 else "balanced"


def grover_state(n, target):
    """Return the state after the optimal number of Grover iterations.

    ``target`` is the index (``0 <= target < 2**n``) of the marked item.
    """
    N = 2**n
    if not 0 <= target < N:
        raise ValueError(f"target must be in [0, {N}), got {target}")
    state = sim.zero_state(n)
    for q in range(n):
        state = sim.apply_gate(state, gates.H, q, n)

    s = np.full(N, 1 / np.sqrt(N))
    diffusion = 2 * np.outer(s, s) - np.eye(N)
    iterations = int(np.floor(np.pi / 4 * np.sqrt(N)))
    for _ in range(iterations):
        state[target] *= -1  # oracle: flip the phase of the marked item
        state = diffusion @ state
    return state


def grovers(n, target, shots=1000, rng=None):
    """Run Grover's search for ``target`` and return measurement counts."""
    return sim.measure_all(grover_state(n, target), shots, rng=rng)


def qft(state, n):
    """Apply the quantum Fourier transform to an ``n``-qubit state.

    Matches the unitary DFT: ``QFT|k> = 1/sqrt(N) * sum_j e^{2 pi i jk/N} |j>``.
    """
    qc = Circuit(n)
    for i in range(n):
        qc.h(i)
        for j in range(i + 1, n):
            angle = 2 * np.pi / 2 ** (j - i + 1)
            qc.add_two_qubit_gate(gates.controlled(gates.phase(angle)), j, i)
    for i in range(n // 2):
        qc.swap(i, n - 1 - i)
    return qc.run(state)

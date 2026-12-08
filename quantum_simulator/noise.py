"""Pauli noise channels, applied to state vectors one random trajectory at a time.

A Pauli channel replaces the state by P|psi> with probability p_P. Sampling which P happened and applying it is an
exact way to simulate the channel: averaged over many runs it reproduces the density matrix, and it keeps the
simulator working with state vectors.
"""

from __future__ import annotations

import numpy as np

from . import gates
from . import simulator as sim

PAULIS = {"I": gates.I, "X": gates.X, "Y": gates.Y, "Z": gates.Z}


def sample_paulis(n, p, kind="depolarizing", rng=None):
    """A random Pauli string on n qubits, each qubit independently hit with probability p.

    kind: 'depolarizing' (X, Y or Z, each p/3), 'bit_flip' (X with probability p) or 'phase_flip' (Z).
    """
    rng = np.random.default_rng() if rng is None else rng
    hit = rng.random(n) < p
    if kind == "depolarizing":
        which = rng.choice(np.array(list("XYZ")), size=n)
    elif kind == "bit_flip":
        which = np.full(n, "X")
    elif kind == "phase_flip":
        which = np.full(n, "Z")
    else:
        raise ValueError(f"unknown noise kind {kind!r}")
    return "".join(w if h else "I" for w, h in zip(which, hit))


def apply_pauli_string(state, pauli, qubits=None):
    """Apply a Pauli string such as 'XIZ' to the listed qubits (default: qubits 0, 1, 2, ...)."""
    qubits = range(len(pauli)) if qubits is None else qubits
    for q, c in zip(qubits, pauli):
        if c != "I":
            state = sim.apply_gate(state, PAULIS[c], q)
    return state


def pauli_probability(pauli, p, kind="depolarizing"):
    """Probability of exactly this Pauli string under the channel of :func:`sample_paulis`."""
    w = sum(c != "I" for c in pauli)
    n = len(pauli)
    if kind == "depolarizing":
        return (p / 3) ** w * (1 - p) ** (n - w)
    allowed = "X" if kind == "bit_flip" else "Z"
    if any(c not in ("I", allowed) for c in pauli):
        return 0.0
    return p**w * (1 - p) ** (n - w)

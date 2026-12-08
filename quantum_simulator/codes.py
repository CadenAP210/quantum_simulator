"""Small quantum error-correcting codes, run as real circuits on the state-vector simulator.

A stabilizer code on n data qubits is fixed by commuting Pauli strings S_1 ... S_m (the stabilizers) whose joint
+1 eigenspace is the code space, plus logical operators X_L and Z_L that act inside it. To correct errors:

1. measure every stabilizer with an ancilla (H, controlled-S_i from the ancilla, H, measure), giving the syndrome;
2. look up the lowest-weight Pauli with that syndrome and apply it.

Measuring the syndrome collapses any error, even a small continuous rotation, onto one Pauli with that syndrome.
That is why correcting X, Y and Z on each qubit is enough to correct every single-qubit error.

Codes here: the 3-qubit bit-flip and phase-flip codes, Shor's 9-qubit code and Steane's 7-qubit code.
"""

from __future__ import annotations

import itertools

import numpy as np

from . import gates
from . import noise
from . import simulator as sim

# ---------------------------------------------------------------------- Pauli strings as bit vectors


def to_bits(pauli):
    """'XIZY' -> (x, z) uint8 arrays."""
    x = np.array([c in "XY" for c in pauli], dtype=np.uint8)
    z = np.array([c in "ZY" for c in pauli], dtype=np.uint8)
    return x, z


def from_bits(x, z):
    return "".join({(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}[(int(a), int(b))] for a, b in zip(x, z))


def commutes(p, q):
    """Two Pauli strings commute iff they differ (anticommute) on an even number of positions."""
    px, pz = to_bits(p)
    qx, qz = to_bits(q)
    return int((px @ qz + pz @ qx) % 2) == 0


def multiply(p, q):
    """Product of two Pauli strings, ignoring the overall phase."""
    px, pz = to_bits(p)
    qx, qz = to_bits(q)
    return from_bits(px ^ qx, pz ^ qz)


def weight(p):
    return sum(c != "I" for c in p)


# ---------------------------------------------------------------------- the code


class StabilizerCode:
    """A stabilizer code encoding one logical qubit, with a minimum-weight lookup decoder."""

    def __init__(self, name, stabilizers, logical_x, logical_z, distance, alphabet="XYZ"):
        self.name = name
        self.alphabet = alphabet  # the Paulis the decoder may use as corrections
        self.stabilizers = list(stabilizers)
        self.logical_x = logical_x
        self.logical_z = logical_z
        self.n = len(logical_x)
        self.distance = distance
        self._check()
        self._sx = np.array([to_bits(s)[0] for s in self.stabilizers])
        self._sz = np.array([to_bits(s)[1] for s in self.stabilizers])
        self.table = self._lookup_table()
        self._zero = None

    def _check(self):
        S = self.stabilizers
        for a, b in itertools.combinations(S, 2):
            if not commutes(a, b):
                raise ValueError(f"stabilizers {a} and {b} do not commute")
        for s in S:
            if not (commutes(s, self.logical_x) and commutes(s, self.logical_z)):
                raise ValueError(f"logical operators must commute with stabilizer {s}")
        if commutes(self.logical_x, self.logical_z):
            raise ValueError("logical X and Z must anticommute")

    # ------------------------------------------------------------------ classical side

    def syndrome(self, pauli):
        """Which stabilizers anticommute with the Pauli: a tuple of bits."""
        x, z = to_bits(pauli)
        return tuple(int(v) for v in (self._sx @ z + self._sz @ x) % 2)

    def _lookup_table(self):
        """For every reachable syndrome, the first lowest-weight Pauli producing it, using only letters from
        the code's alphabet (X before Y before Z, low qubits first)."""
        table = {}
        target = 2 ** len(self.stabilizers) if self.alphabet == "XYZ" else None
        for w in range(self.n + 1):
            for qubits in itertools.combinations(range(self.n), w):
                for letters in itertools.product(self.alphabet, repeat=w):
                    p = ["I"] * self.n
                    for q, c in zip(qubits, letters):
                        p[q] = c
                    p = "".join(p)
                    table.setdefault(self.syndrome(p), p)
            if len(table) == target:
                break
        return table

    def is_logical_error(self, residual):
        """After correction the residual has zero syndrome; it is harmless iff it is in the stabilizer group,
        i.e. iff it commutes with both logical operators."""
        assert not any(self.syndrome(residual))
        return not (commutes(residual, self.logical_x) and commutes(residual, self.logical_z))

    def fails(self, error):
        return self.is_logical_error(multiply(error, self.table[self.syndrome(error)]))

    def failure_counts(self, kind="depolarizing"):
        """A[w] = the number of weight-w Pauli errors (in the channel's alphabet) that the decoder gets wrong.

        Then the exact logical error rate is p_L = sum_w A[w] q^w (1 - p)^(n - w), with q = p/3 for depolarizing
        noise and q = p for bit or phase flips. This enumerates all 4^n (or 2^n) errors.
        """
        alphabet = {"depolarizing": "IXYZ", "bit_flip": "IX", "phase_flip": "IZ"}[kind]
        A = np.zeros(self.n + 1, dtype=np.int64)
        for letters in itertools.product(alphabet, repeat=self.n):
            e = "".join(letters)
            if self.fails(e):
                A[weight(e)] += 1
        return A

    def exact_logical_error_rate(self, p, kind="depolarizing", counts=None):
        A = self.failure_counts(kind) if counts is None else counts
        q = p / 3 if kind == "depolarizing" else p
        w = np.arange(self.n + 1)
        return float(np.sum(A * q**w * (1 - p) ** (self.n - w)))

    # ------------------------------------------------------------------ quantum side

    def _project(self, state, pauli):
        """(I + P)/2 on the data qubits."""
        return 0.5 * (state + noise.apply_pauli_string(state, pauli))

    def logical_zero(self):
        """|0_L>: |00...0> projected onto the code space and onto Z_L = +1."""
        if self._zero is None:
            psi = sim.zero_state(self.n)
            for s in self.stabilizers + [self.logical_z]:
                psi = self._project(psi, s)
            norm = np.linalg.norm(psi)
            if norm < 1e-12:
                raise ValueError("|0...0> has no overlap with |0_L>")
            self._zero = psi / norm
        return self._zero

    def encode(self, alpha, beta):
        """alpha |0_L> + beta |1_L>, with |1_L> = X_L |0_L>."""
        zero = self.logical_zero()
        one = noise.apply_pauli_string(zero, self.logical_x)
        psi = alpha * zero + beta * one
        return psi / np.linalg.norm(psi)

    def measure_syndrome(self, data_state, rng=None):
        """Measure every stabilizer with one ancilla (qubit n), reused and reset each time.

        Returns (syndrome, data state after the measurements collapsed it).
        """
        rng = np.random.default_rng() if rng is None else rng
        n = self.n
        state = np.kron(data_state, sim.zero_state(1))
        ctrl = {c: gates.controlled(noise.PAULIS[c]) for c in "XYZ"}
        bits = []
        for s in self.stabilizers:
            state = sim.apply_gate(state, gates.H, n)
            for q, c in enumerate(s):
                if c != "I":
                    state = sim.apply_two_qubit_gate(state, ctrl[c], n, q)
            state = sim.apply_gate(state, gates.H, n)
            m, state = sim.measure_qubit(state, n, rng)
            if m:
                state = sim.apply_gate(state, gates.X, n)  # reset the ancilla to |0>
            bits.append(m)
        data = state.reshape(2**n, 2)[:, 0]
        return tuple(bits), data / np.linalg.norm(data)

    def correct(self, data_state, rng=None):
        """Measure the syndrome and apply the decoder's correction. Returns (syndrome, correction, state)."""
        syn, state = self.measure_syndrome(data_state, rng)
        fix = self.table[syn]
        return syn, fix, noise.apply_pauli_string(state, fix)

    def run(self, alpha, beta, error=None, unitary=None, rng=None):
        """Encode, damage, correct, and return the fidelity with the undamaged encoded state.

        error: a Pauli string; unitary: (qubit, 2x2 matrix) for an arbitrary single-qubit error.
        """
        ideal = self.encode(alpha, beta)
        psi = ideal
        if error is not None:
            psi = noise.apply_pauli_string(psi, error)
        if unitary is not None:
            q, U = unitary
            psi = sim.apply_gate(psi, U, q)
        _, _, out = self.correct(psi, rng)
        return float(np.abs(np.vdot(ideal, out)) ** 2)

    def monte_carlo(self, p, shots, kind="depolarizing", rng=None):
        """Logical error rate by full circuit simulation: random logical state, sampled noise, ancilla syndrome
        extraction, correction. A shot fails when the fidelity falls below 1 - 1e-9."""
        rng = np.random.default_rng() if rng is None else rng
        fails = 0
        for _ in range(shots):
            a, b = rng.normal(size=2) + 1j * rng.normal(size=2)
            e = noise.sample_paulis(self.n, p, kind, rng)
            if self.run(a, b, error=e, rng=rng) < 1 - 1e-9:
                fails += 1
        return fails / shots


# ---------------------------------------------------------------------- the codes


def bit_flip_code():
    """|0_L> = |000>, |1_L> = |111>. Corrects one X; blind to Z."""
    return StabilizerCode("3-qubit bit flip", ["ZZI", "IZZ"], logical_x="XXX", logical_z="ZII", distance=1,
                          alphabet="X")


def phase_flip_code():
    """|0_L> = |+++>, |1_L> = |--->. Corrects one Z; blind to X."""
    return StabilizerCode("3-qubit phase flip", ["XXI", "IXX"], logical_x="ZZZ", logical_z="XII", distance=1,
                          alphabet="Z")


def shor_code():
    """Shor (1995): three bit-flip codes inside a phase-flip code. [[9, 1, 3]], and degenerate: Z errors within
    one block of three have the same effect and the same syndrome."""
    stab = ["ZZIIIIIII", "IZZIIIIII", "IIIZZIIII", "IIIIZZIII", "IIIIIIZZI", "IIIIIIIZZ",
            "XXXXXXIII", "IIIXXXXXX"]
    return StabilizerCode("Shor [[9,1,3]]", stab, logical_x="ZZZZZZZZZ", logical_z="XXXXXXXXX", distance=3)


def steane_code():
    """Steane (1996): the CSS code built from the [7, 4] Hamming code. [[7, 1, 3]]."""
    rows = ["IIIXXXX", "IXXIIXX", "XIXIXIX"]
    stab = rows + [r.replace("X", "Z") for r in rows]
    return StabilizerCode("Steane [[7,1,3]]", stab, logical_x="XXXXXXX", logical_z="ZZZZZZZ", distance=3)


ALL = {"bit_flip": bit_flip_code, "phase_flip": phase_flip_code, "shor": shor_code, "steane": steane_code}

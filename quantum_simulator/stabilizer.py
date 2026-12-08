"""Stabilizer (Clifford) simulation with the Aaronson–Gottesman tableau.

A state-vector simulator needs ``2**n`` amplitudes, so a distance-5 surface code (49 qubits) is far out of reach.
Circuits made only of Clifford gates (H, S, CNOT and Pauli gates) and Pauli measurements are different: the state
is fixed by ``n`` Pauli operators that stabilize it, and each gate just rewrites those operators. Aaronson and
Gottesman (2004) store them, together with ``n`` "destabilizers", in a ``2n x (2n + 1)`` table of bits:

* row ``i`` holds a Pauli string as bit vectors ``x`` and ``z`` (``X`` = (1, 0), ``Z`` = (0, 1), ``Y`` = (1, 1))
  and a sign bit ``r`` for ``(-1)**r``;
* rows ``0 .. n-1`` are destabilizers, rows ``n .. 2n-1`` the stabilizers.

Gates cost ``O(n)`` bit operations and a measurement ``O(n**2)``, so thousands of qubits are cheap.

Qubit ``a`` here is qubit ``a`` in the state-vector simulator, so the two can run the same circuit and be compared.

Reference: S. Aaronson and D. Gottesman, "Improved simulation of stabilizer circuits", Phys. Rev. A 70, 052328 (2004).
"""

from __future__ import annotations

import numpy as np

_PAULI_CHARS = {(0, 0): "I", (1, 0): "X", (0, 1): "Z", (1, 1): "Y"}


def _g(x1, z1, x2, z2):
    """Exponent of i picked up when the Pauli (x1, z1) multiplies (x2, z2), elementwise.

    0 for I; for Y it is z2 - x2; for X it is z2 (2 x2 - 1); for Z it is x2 (1 - 2 z2).
    """
    x1, z1, x2, z2 = (np.asarray(a, dtype=np.int64) for a in (x1, z1, x2, z2))
    return np.where(
        (x1 == 1) & (z1 == 1),
        z2 - x2,
        np.where((x1 == 1) & (z1 == 0), z2 * (2 * x2 - 1), np.where((x1 == 0) & (z1 == 1), x2 * (1 - 2 * z2), 0)),
    )


class Tableau:
    """An ``n``-qubit stabilizer state, starting in ``|00...0>``."""

    def __init__(self, n, rng=None):
        self.n = int(n)
        self.x = np.zeros((2 * n, n), dtype=np.uint8)
        self.z = np.zeros((2 * n, n), dtype=np.uint8)
        self.r = np.zeros(2 * n, dtype=np.uint8)
        self.x[np.arange(n), np.arange(n)] = 1  # destabilizers X_i
        self.z[n + np.arange(n), np.arange(n)] = 1  # stabilizers Z_i
        self.rng = np.random.default_rng() if rng is None else rng

    def copy(self):
        t = Tableau.__new__(Tableau)
        t.n = self.n
        t.x, t.z, t.r = self.x.copy(), self.z.copy(), self.r.copy()
        t.rng = self.rng
        return t

    # ------------------------------------------------------------------ Clifford gates

    def h(self, a):
        x, z = self.x[:, a].copy(), self.z[:, a].copy()
        self.r ^= x & z
        self.x[:, a], self.z[:, a] = z, x
        return self

    def s(self, a):
        self.r ^= self.x[:, a] & self.z[:, a]
        self.z[:, a] ^= self.x[:, a]
        return self

    def cnot(self, a, b):
        xa, za, xb, zb = self.x[:, a], self.z[:, a], self.x[:, b], self.z[:, b]
        self.r ^= xa & zb & (xb ^ za ^ 1)
        self.x[:, b] ^= xa
        self.z[:, a] ^= zb
        return self

    cx = cnot

    def cz(self, a, b):
        return self.h(b).cnot(a, b).h(b)

    def x_gate(self, a):
        """Pauli X: flips the sign of every row with a Z or Y on qubit a."""
        self.r ^= self.z[:, a]
        return self

    def z_gate(self, a):
        self.r ^= self.x[:, a]
        return self

    def y_gate(self, a):
        self.r ^= self.x[:, a] ^ self.z[:, a]
        return self

    def sdg(self, a):
        return self.s(a).s(a).s(a)

    def pauli(self, a, p):
        """Apply the Pauli 'I', 'X', 'Y' or 'Z' to qubit a (how errors are injected)."""
        if p == "X":
            self.x_gate(a)
        elif p == "Y":
            self.y_gate(a)
        elif p == "Z":
            self.z_gate(a)
        return self

    # ------------------------------------------------------------------ row arithmetic

    def _rowsum(self, h, i):
        """Row h <- row h * row i (rows may be an array of indices for h), keeping the sign right."""
        h = np.atleast_1d(h)
        phase = 2 * self.r[h].astype(np.int64) + 2 * int(self.r[i])
        phase += _g(self.x[i][None, :], self.z[i][None, :], self.x[h], self.z[h]).sum(axis=1)
        self.r[h] = (np.mod(phase, 4) == 2).astype(np.uint8)
        self.x[h] ^= self.x[i]
        self.z[h] ^= self.z[i]

    # ------------------------------------------------------------------ measurement

    def measure(self, a, forced=None):
        """Measure qubit a in the Z basis and collapse. Returns (outcome, deterministic).

        ``forced`` fixes the outcome of a random measurement (used to post-select); it is ignored when the
        outcome is determined by the state.
        """
        n = self.n
        hits = np.flatnonzero(self.x[n:, a]) + n
        if hits.size:  # some stabilizer anticommutes with Z_a: the outcome is a fair coin
            p = int(hits[0])
            others = np.flatnonzero(self.x[:, a])
            others = others[others != p]
            if others.size:
                self._rowsum(others, p)
            self.x[p - n], self.z[p - n], self.r[p - n] = self.x[p], self.z[p], self.r[p]
            self.x[p] = 0
            self.z[p] = 0
            self.z[p, a] = 1
            outcome = int(self.rng.integers(2)) if forced is None else int(forced)
            self.r[p] = outcome
            return outcome, False
        # Z_a is (up to sign) a product of stabilizers: accumulate that product in a scratch row
        sx = np.zeros(n, dtype=np.uint8)
        sz = np.zeros(n, dtype=np.uint8)
        sr = 0
        for i in np.flatnonzero(self.x[:n, a]):
            row = i + n
            phase = 2 * sr + 2 * int(self.r[row]) + int(_g(self.x[row], self.z[row], sx, sz).sum())
            sr = 1 if phase % 4 == 2 else 0
            sx ^= self.x[row]
            sz ^= self.z[row]
        return sr, True

    def reset(self, a):
        """Measure and flip back to |0>."""
        m, _ = self.measure(a)
        if m:
            self.x_gate(a)
        return self

    # ------------------------------------------------------------------ inspection

    def stabilizers(self):
        """The stabilizer generators as strings like '+XZI' or '-YYZ'."""
        n = self.n
        out = []
        for i in range(n, 2 * n):
            s = "".join(_PAULI_CHARS[(int(self.x[i, j]), int(self.z[i, j]))] for j in range(n))
            out.append(("-" if self.r[i] else "+") + s)
        return out

    def expectation(self, pauli):
        """<P> for a Pauli string such as 'ZZI' (no sign): +1, -1 or 0. Does not disturb the state."""
        n = self.n
        px = np.array([c in "XY" for c in pauli], dtype=np.uint8)
        pz = np.array([c in "ZY" for c in pauli], dtype=np.uint8)
        # P is in the stabilizer group iff it commutes with every stabilizer; then <P> = ±1
        anti = (self.x[n:] @ pz + self.z[n:] @ px) % 2
        if anti.any():
            return 0
        # write P as a product of stabilizers: stabilizer i is included iff P anticommutes with destabilizer i
        use = (self.x[:n] @ pz + self.z[:n] @ px) % 2
        sx = np.zeros(n, dtype=np.uint8)
        sz = np.zeros(n, dtype=np.uint8)
        sr = 0
        for i in np.flatnonzero(use):
            row = i + n
            phase = 2 * sr + 2 * int(self.r[row]) + int(_g(self.x[row], self.z[row], sx, sz).sum())
            sr = 1 if phase % 4 == 2 else 0
            sx ^= self.x[row]
            sz ^= self.z[row]
        # the product equals sign * (Y factors appear as XZ products; compare letter by letter)
        assert np.array_equal(sx, px) and np.array_equal(sz, pz)
        return -1 if sr else 1


def pauli_matrix_string(state_apply, pauli, state):
    """Apply a signed Pauli string like '-XZY' to a state vector with the state-vector simulator's ``apply_gate``.

    Kept here so tests can check that a tableau's stabilizers really stabilize the matching state vector.
    """
    from . import gates

    sign = -1 if pauli[0] == "-" else 1
    body = pauli.lstrip("+-")
    mats = {"I": None, "X": gates.X, "Y": gates.Y, "Z": gates.Z}
    out = state
    for q, c in enumerate(body):
        if mats[c] is not None:
            out = state_apply(out, mats[c], q)
    return sign * out

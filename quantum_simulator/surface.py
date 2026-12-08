"""The rotated surface code, decoded with union-find.

Layout (distance d): d x d data qubits on a grid. Every square face of the grid carries a four-qubit stabilizer,
alternately X-type and Z-type like a chessboard, and half of the faces just outside the grid carry two-qubit
stabilizers: X-type along the top and bottom edges, Z-type along the left and right. That gives (d^2 - 1)/2
stabilizers of each type and one logical qubit. The logical X is a column of X's (top edge to bottom edge) and the
logical Z a row of Z's; any error chain that reaches across the grid is a logical error, so the code distance is d.

Decoding: an X error on a data qubit flips the Z stabilizers next to it (one or two of them). Make a graph whose
vertices are the Z stabilizers plus one "boundary" vertex, and whose edges are the data qubits. The flipped
stabilizers (defects) are the ends of the error chains, and the decoder has to pair them up, or pair them with the
boundary, along short paths. Union-find (Delfosse & Nickerson 2017) does this in almost linear time: grow a cluster
around every defect by half an edge at a time, merging clusters that meet, until every cluster holds an even number
of defects or touches the boundary; then "peel" a spanning tree of each cluster from its leaves inward to choose the
correction. Z errors are decoded the same way on the X stabilizers.

Noise models:

* code capacity: independent X errors on data qubits, perfect syndrome measurement;
* phenomenological: d rounds of syndrome measurement, each preceded by data errors (probability p) and each
  measurement result wrong with probability p, then a perfect readout of the data. Decoding happens on a 3-D graph
  whose extra (time) edges are measurement errors.

Each model has a threshold: below it, a bigger code means fewer logical errors.
"""

from __future__ import annotations

import itertools

import numpy as np

from .stabilizer import Tableau

# ---------------------------------------------------------------------- the layout


class RotatedSurfaceCode:
    def __init__(self, d):
        if d < 3 or d % 2 == 0:
            raise ValueError("distance must be odd and at least 3")
        self.d = d
        self.n = d * d
        self.x_checks, self.z_checks = [], []  # lists of data-qubit index tuples
        self.x_faces, self.z_faces = [], []  # the face (top-left corner) each check sits on
        for i in range(-1, d):
            for j in range(-1, d):
                support = tuple((i + a) * d + (j + b) for a in (0, 1) for b in (0, 1)
                                if 0 <= i + a < d and 0 <= j + b < d)
                is_x = (i + j) % 2 == 0
                interior = 0 <= i <= d - 2 and 0 <= j <= d - 2
                top_bottom = (i in (-1, d - 1)) and 0 <= j <= d - 2
                left_right = (j in (-1, d - 1)) and 0 <= i <= d - 2
                if interior or (top_bottom and is_x) or (left_right and not is_x):
                    (self.x_checks if is_x else self.z_checks).append(support)
                    (self.x_faces if is_x else self.z_faces).append((i, j))
        self.hx = self._matrix(self.x_checks)
        self.hz = self._matrix(self.z_checks)
        self.logical_x = np.zeros(self.n, dtype=np.uint8)
        self.logical_x[[r * d for r in range(d)]] = 1  # column 0
        self.logical_z = np.zeros(self.n, dtype=np.uint8)
        self.logical_z[list(range(d))] = 1  # row 0
        self._check()

    def _matrix(self, checks):
        h = np.zeros((len(checks), self.n), dtype=np.uint8)
        for k, s in enumerate(checks):
            h[k, list(s)] = 1
        return h

    def _check(self):
        m = (self.d**2 - 1) // 2
        assert len(self.x_checks) == len(self.z_checks) == m
        assert not ((self.hx.astype(int) @ self.hz.T) % 2).any(), "X and Z checks must commute"
        assert not ((self.hz.astype(int) @ self.logical_x) % 2).any()  # X_L commutes with Z checks
        assert not ((self.hx.astype(int) @ self.logical_z) % 2).any()
        assert int(self.logical_x @ self.logical_z) % 2 == 1

    def pauli_strings(self):
        """Stabilizers as Pauli strings (for the tableau and for printing)."""
        out = []
        for checks, c in ((self.x_checks, "X"), (self.z_checks, "Z")):
            for s in checks:
                p = ["I"] * self.n
                for q in s:
                    p[q] = c
                out.append("".join(p))
        return out

    def graph(self, kind="X"):
        """Decoding graph for errors of this kind ('X' errors are seen by Z checks)."""
        h = self.hz if kind == "X" else self.hx
        return DecodingGraph.from_checks(h)


# ---------------------------------------------------------------------- union-find decoding


class DecodingGraph:
    """Vertices 0..nv-2 are checks (detectors); vertex nv-1 is the boundary. Edge k joins u[k] and v[k]."""

    def __init__(self, nv, u, v):
        self.nv = int(nv)
        self.boundary = self.nv - 1
        self.u = np.asarray(u, dtype=int)
        self.v = np.asarray(v, dtype=int)
        self.adj = [[] for _ in range(self.nv)]
        for k, (a, b) in enumerate(zip(self.u, self.v)):
            self.adj[a].append(k)
            self.adj[b].append(k)

    @classmethod
    def from_checks(cls, h):
        """One edge per column of the parity-check matrix (per data qubit)."""
        m = h.shape[0]
        u, v = [], []
        for q in range(h.shape[1]):
            rows = np.flatnonzero(h[:, q])
            if len(rows) == 2:
                u.append(rows[0]), v.append(rows[1])
            elif len(rows) == 1:
                u.append(rows[0]), v.append(m)
            else:
                raise ValueError(f"qubit {q} is in {len(rows)} checks")
        return cls(m + 1, u, v)

    def syndrome(self, edges_flipped):
        """Which detectors an error on these edges lights up (the boundary never lights)."""
        s = np.zeros(self.nv, dtype=np.uint8)
        np.add.at(s, self.u[edges_flipped == 1], 1)
        np.add.at(s, self.v[edges_flipped == 1], 1)
        s %= 2
        s[self.boundary] = 0
        return s

    def decode(self, defects):
        """Union-find decoding. defects: 0/1 per vertex (boundary ignored). Returns 0/1 per edge."""
        nv, B = self.nv, self.boundary
        defects = np.asarray(defects, dtype=np.uint8).copy()
        defects[B] = 0
        parent = list(range(nv))
        parity = defects.astype(int).tolist()
        touches = [False] * nv
        touches[B] = True
        members = {}
        support = np.zeros(len(self.u), dtype=np.int8)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra == rb:
                return
            ma, mb = members.setdefault(ra, [ra]), members.setdefault(rb, [rb])
            if len(ma) < len(mb):
                ra, rb, ma, mb = rb, ra, mb, ma
            parent[rb] = ra
            ma.extend(mb)
            del members[rb]
            parity[ra] ^= parity[rb]
            touches[ra] = touches[ra] or touches[rb]

        active = [int(v) for v in np.flatnonzero(defects)]
        for v in active:
            members[v] = [v]
        while active:
            full = []
            for root in active:
                for a in members[root]:
                    for e in self.adj[a]:
                        if support[e] < 2:
                            support[e] += 1
                            if support[e] == 2:
                                full.append(e)
            for e in full:
                union(self.u[e], self.v[e])
            roots = {find(r) for r in active}
            active = [r for r in roots if parity[r] and not touches[r]]

        # peel: a spanning forest of the fully grown edges, rooted at the boundary where a cluster reaches it
        grown = support == 2
        seen = np.zeros(nv, dtype=bool)
        correction = np.zeros(len(self.u), dtype=np.uint8)
        starts = [B] + [int(v) for v in np.flatnonzero(defects)]
        for s in starts:
            if seen[s]:
                continue
            order, via = [s], {s: -1}
            seen[s] = True
            k = 0
            while k < len(order):
                a = order[k]
                k += 1
                for e in self.adj[a]:
                    if not grown[e]:
                        continue
                    b = self.v[e] if self.u[e] == a else self.u[e]
                    if not seen[b]:
                        seen[b] = True
                        via[b] = e
                        order.append(b)
            for a in reversed(order[1:]):
                if defects[a]:
                    e = via[a]
                    correction[e] ^= 1
                    b = self.v[e] if self.u[e] == a else self.u[e]
                    defects[a] = 0
                    if b != B:
                        defects[b] ^= 1
        return correction


def lookup_decoder(code, kind="X"):
    """Exact minimum-weight decoding by brute force: for each syndrome, the lightest error with it. Small d only."""
    h = code.hz if kind == "X" else code.hx
    n = code.n
    if n > 16:
        raise ValueError("lookup decoding enumerates 2^n errors; use d = 3")
    table = {}
    for w in range(n + 1):
        for qs in itertools.combinations(range(n), w):
            e = np.zeros(n, dtype=np.uint8)
            e[list(qs)] = 1
            table.setdefault(tuple((h.astype(int) @ e) % 2), e)
        if len(table) == 2 ** h.shape[0]:
            break
    return lambda syndrome: table[tuple(int(x) for x in syndrome)]


# ---------------------------------------------------------------------- experiments


def code_capacity(d, p, shots, rng=None, decoder="uf"):
    """Logical error rate under independent X errors with probability p and perfect syndromes."""
    rng = np.random.default_rng() if rng is None else rng
    code = RotatedSurfaceCode(d)
    g = code.graph("X")
    lut = lookup_decoder(code) if decoder == "lookup" else None
    fails = 0
    for _ in range(shots):
        e = (rng.random(code.n) < p).astype(np.uint8)
        if decoder == "lookup":
            c = lut((code.hz.astype(int) @ e) % 2)
        else:
            c = g.decode(g.syndrome(e))
        r = e ^ c
        assert not ((code.hz.astype(int) @ r) % 2).any()
        fails += int(r @ code.logical_z) % 2
    return fails / shots


def corrects_all_up_to(d, weight, decoder="uf"):
    """Check every X error of the given weight (and lower) exhaustively. Returns the number that fail."""
    code = RotatedSurfaceCode(d)
    g = code.graph("X")
    lut = lookup_decoder(code) if decoder == "lookup" else None
    failures = 0
    for w in range(1, weight + 1):
        for qs in itertools.combinations(range(code.n), w):
            e = np.zeros(code.n, dtype=np.uint8)
            e[list(qs)] = 1
            c = lut((code.hz.astype(int) @ e) % 2) if lut else g.decode(g.syndrome(e))
            failures += int((e ^ c) @ code.logical_z) % 2
    return failures


class Phenomenological:
    """d noisy rounds plus a perfect final round, decoded on the space-time graph."""

    def __init__(self, d, rounds=None):
        self.code = RotatedSurfaceCode(d)
        self.rounds = d if rounds is None else int(rounds)
        h = self.code.hz
        m, n = h.shape
        T = self.rounds
        layers = T + 1  # detector layers: rounds 0..T-1 noisy, round T from the data readout
        B = m * layers
        u, v = [], []
        space = DecodingGraph.from_checks(h)
        for t in range(T):  # data errors before round t: space edges in layer t
            for a, b in zip(space.u, space.v):
                u.append(a + t * m)
                v.append(B if b == m else b + t * m)
        self.n_space = len(u)
        for t in range(T):  # measurement error in round t: joins (a, t) and (a, t + 1)
            for a in range(m):
                u.append(a + t * m)
                v.append(a + (t + 1) * m)
        self.graph = DecodingGraph(B + 1, u, v)
        self.m, self.n = m, n

    def sample(self, p, rng):
        """Returns (detection events, the net data error)."""
        h = self.code.hz.astype(int)
        m, n, T = self.m, self.n, self.rounds
        e = np.zeros(n, dtype=np.uint8)
        prev = np.zeros(m, dtype=np.uint8)
        events = np.zeros(m * (T + 1) + 1, dtype=np.uint8)
        for t in range(T):
            e ^= (rng.random(n) < p).astype(np.uint8)
            s = ((h @ e) % 2).astype(np.uint8) ^ (rng.random(m) < p).astype(np.uint8)
            events[t * m:(t + 1) * m] = s ^ prev
            prev = s
        s = ((h @ e) % 2).astype(np.uint8)  # perfect readout of the data
        events[T * m:(T + 1) * m] = s ^ prev
        return events, e

    def logical_error_rate(self, p, shots, rng=None):
        rng = np.random.default_rng() if rng is None else rng
        fails = 0
        n = self.n
        for _ in range(shots):
            events, e = self.sample(p, rng)
            c = self.graph.decode(events)
            net = c[: self.n_space].reshape(self.rounds, n).sum(axis=0) % 2
            r = e ^ net.astype(np.uint8)
            fails += int(r @ self.code.logical_z) % 2
        return fails / shots


# ---------------------------------------------------------------------- the syndrome circuit on the tableau


def syndrome_circuit_round(code, tab, rng=None):
    """One round of stabilizer measurement with one ancilla per check (ancillas follow the data qubits).

    Z checks: CNOT from each data qubit into the ancilla. X checks: H on the ancilla, CNOT from the ancilla into each
    data qubit, H. Each ancilla is measured and reset. Returns (x syndrome, z syndrome).
    """
    n = code.n
    mx = len(code.x_checks)
    out_x, out_z = [], []
    for k, s in enumerate(code.x_checks):
        a = n + k
        tab.h(a)
        for q in s:
            tab.cnot(a, q)
        tab.h(a)
        m, _ = tab.measure(a)
        out_x.append(m)
        if m:
            tab.x_gate(a)
    for k, s in enumerate(code.z_checks):
        a = n + mx + k
        for q in s:
            tab.cnot(q, a)
        m, _ = tab.measure(a)
        out_z.append(m)
        if m:
            tab.x_gate(a)
    return np.array(out_x, dtype=np.uint8), np.array(out_z, dtype=np.uint8)


def tableau_memory(d, errors, rng=None):
    """Prepare |0_L>, take a reference syndrome round, apply a list of (qubit, Pauli) errors, take another round,
    decode both X and Z syndromes with union-find, apply the corrections and read the logical Z.

    Returns (logical Z after correction, x syndrome change, z syndrome change). |0_L> has Z_L = +1, so +1 means
    the memory survived.
    """
    code = RotatedSurfaceCode(d)
    nq = code.n + len(code.x_checks) + len(code.z_checks)
    tab = Tableau(nq, rng=rng)
    ref_x, ref_z = syndrome_circuit_round(code, tab)  # projects |0...0> onto the code space
    for q, pauli in errors:
        tab.pauli(q, pauli)
    sx, sz = syndrome_circuit_round(code, tab)
    dx, dz = sx ^ ref_x, sz ^ ref_z
    gx, gz = code.graph("X"), code.graph("Z")
    fix_x = gx.decode(np.append(dz, 0))  # X errors show up on Z checks
    fix_z = gz.decode(np.append(dx, 0))
    for q in np.flatnonzero(fix_x):
        tab.x_gate(int(q))
    for q in np.flatnonzero(fix_z):
        tab.z_gate(int(q))
    zl = "".join("Z" if b else "I" for b in code.logical_z) + "I" * (nq - code.n)
    return tab.expectation(zl), dx, dz
